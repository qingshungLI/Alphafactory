#!/usr/bin/env python3
"""
AlphaFactory — 因子组合引擎 (AlphaForge 动态组合)
===================================================
核心思想 (来自 AlphaForge, KDD 2024):
  每个时间切片动态选择 top-K 因子, 用 Bayesian 优化搜索最优权重,
  自适应地调整因子组合以应对市场变化.

算法流程:
  1. 滚动窗口计算每个因子的 EWMA-ICIR
  2. 每日动态选择 top-K 因子 (近期表现最优)
  3. 用 Optuna/网格搜索在验证窗口上搜索最优权重
  4. z-score 标准化后加权合成 Mega-Alpha
  5. 可选: LightGBM stacking 做非线性修正

优势 (相比分层 Tier-A/B/C):
  - 单一统一框架, 自动包含 ICIR 加权 + ML + 动态选择
  - Bayesian 优化替代手动网格, 搜索空间更大更高效
  - 完全避免固定默认权重的问题

用法:
    python scripts/combination/combine_factors.py
    python scripts/combination/combine_factors.py --top-k 15 --opt-method bayesian
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory"))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from config.settings import (
    ZOO_DIR, VALIDATED_DIR, QLIB_URI,
    BACKTEST_START, BACKTEST_END, BACKTEST_TOP_N,
    IC_TRAIN_START, IC_TRAIN_END, IC_TEST_START, IC_TEST_END,
)

# =========================================================================
# 1. 数据加载
# =========================================================================

def load_factor_pool() -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.Series], List[dict]]:
    """
    从因子池加载所有活跃因子的值和 IC 序列.
    如果因子值缺失但有表达式, 则尝试重新计算.

    Returns
    -------
    factor_dict : {factor_id: DataFrame(date × stock)}
    ic_dict : {factor_id: IC Series}
    registry : list of factor meta dicts
    """
    from factor_pool import _load_registry

    registry = _load_registry()
    active = [r for r in registry if r.get("status") == "active"]

    factor_dict = {}
    ic_dict = {}
    need_recompute = []

    for r in active:
        fid = r["factor_id"]
        val_path = ZOO_DIR / f"{fid}.parquet"
        ic_path = ZOO_DIR / f"{fid}_ic.parquet"

        if val_path.exists():
            try:
                factor_dict[fid] = pd.read_parquet(val_path)
            except Exception:
                need_recompute.append(r)
        else:
            need_recompute.append(r)

        if ic_path.exists():
            try:
                df = pd.read_parquet(ic_path)
                col = "rank_ic" if "rank_ic" in df.columns else df.columns[0]
                ic_dict[fid] = df[col]
            except Exception:
                pass

    # ── 对缺失值的因子尝试从表达式重新计算 ──
    if need_recompute:
        print(f"  {len(need_recompute)} 个因子缺少值文件, 尝试重新计算...")
        try:
            from evaluation.ic_evaluator import load_all_fields, calc_rank_ic_series
            from evaluation.expression_eval import ExpressionEvaluator
            fields, label = load_all_fields()
            evaluator = ExpressionEvaluator(fields)

            for r in need_recompute:
                fid = r["factor_id"]
                expr = r.get("expression", "")
                if not expr:
                    continue
                try:
                    fdf = evaluator.evaluate(expr)
                    factor_dict[fid] = fdf
                    # 顺便保存到 zoo 防止下次重复计算
                    fdf.to_parquet(ZOO_DIR / f"{fid}.parquet")
                    # 如果 IC 也缺失, 一并计算
                    if fid not in ic_dict:
                        ic_s = calc_rank_ic_series(fdf, label)
                        if len(ic_s) > 0:
                            ic_dict[fid] = ic_s
                            ic_s.to_frame("rank_ic").to_parquet(ZOO_DIR / f"{fid}_ic.parquet")
                    print(f"    ✅ 重算: {fid} ({expr[:40]}...)")
                except Exception as e:
                    print(f"    ❌ 重算失败: {fid}: {e}")
        except Exception as e:
            print(f"  ⚠️ 无法加载数据进行重算: {e}")

    print(f"因子池加载: {len(factor_dict)} 个因子值, {len(ic_dict)} 个 IC 序列")
    return factor_dict, ic_dict, active


def load_returns() -> pd.DataFrame:
    """加载收益率数据."""
    from evaluation.ic_evaluator import load_all_fields
    _, label = load_all_fields()
    return label


# =========================================================================
# 2. 滚动 EWMA-ICIR 计算
# =========================================================================

def compute_ewma_icir(ic_series: pd.Series,
                      as_of: pd.Timestamp,
                      lookback: int = 252,
                      halflife: int = 63) -> float:
    """
    计算截止 as_of 的 EWMA-ICIR.
    正值表示因子预测力为正, 负值或零表示无效.
    """
    s = ic_series[ic_series.index < as_of].dropna().iloc[-lookback:]
    if len(s) < 20:
        return 0.0
    decay = np.exp(-np.log(2) / halflife * np.arange(len(s) - 1, -1, -1))
    decay /= decay.sum()
    wmean = float((s.values * decay).sum())
    std = float(s.std()) + 1e-10
    return wmean / std


# =========================================================================
# 3. 动态因子选择 + 权重优化
# =========================================================================

class AlphaForgeCombiner:
    """
    AlphaForge 风格的动态因子组合器.

    核心: 每个再平衡周期:
      1) 根据近期 ICIR 选 top-K 因子
      2) 在验证窗口上搜索最优权重 (Bayesian / Grid)
      3) 用优化后的权重合成当期 Mega-Alpha

    Parameters
    ----------
    top_k : int
        每期动态选择的因子数
    lookback_icir : int
        ICIR 滚动窗口 (交易日)
    halflife : int
        EWMA 半衰期
    val_window : int
        权重优化的验证窗口长度 (交易日)
    rebalance_freq : int
        权重再优化频率 (交易日, 默认 21 ≈ 月频)
    opt_method : str
        'bayesian' (Optuna) 或 'grid'
    opt_trials : int
        Bayesian 优化试验次数
    use_lgb_stack : bool
        是否用 LightGBM 做非线性 stacking
    """

    def __init__(self,
                 top_k: int = 15,
                 lookback_icir: int = 252,
                 halflife: int = 63,
                 val_window: int = 60,
                 rebalance_freq: int = 21,
                 opt_method: str = "bayesian",
                 opt_trials: int = 50,
                 use_lgb_stack: bool = False):
        self.top_k = top_k
        self.lookback_icir = lookback_icir
        self.halflife = halflife
        self.val_window = val_window
        self.rebalance_freq = rebalance_freq
        self.opt_method = opt_method
        self.opt_trials = opt_trials
        self.use_lgb_stack = use_lgb_stack

        # 缓存
        self._current_weights: Dict[str, float] = {}
        self._current_selected: List[str] = []
        self._days_since_rebal: int = 999
        self._weight_history: List[dict] = []

    def _select_top_k(self,
                      ic_dict: Dict[str, pd.Series],
                      factor_dict: Dict[str, pd.DataFrame],
                      as_of: pd.Timestamp) -> List[str]:
        """选择近期 |ICIR| 最高的 top-K 因子.
        
        既选正 ICIR 也选负 ICIR (负的用反向信号).
        """
        scores = {}
        for fid in ic_dict:
            if fid not in factor_dict:
                continue
            icir = compute_ewma_icir(ic_dict[fid], as_of,
                                     self.lookback_icir, self.halflife)
            abs_icir = abs(icir)
            if abs_icir > 0.01:  # 最低门槛
                scores[fid] = abs_icir

        k = min(self.top_k, len(scores))
        if k == 0:
            # 如果没有通过门槛的因子, 降低门槛, 至少选一些
            for fid in ic_dict:
                if fid not in factor_dict:
                    continue
                icir = compute_ewma_icir(ic_dict[fid], as_of,
                                         self.lookback_icir, self.halflife)
                scores[fid] = abs(icir) + 1e-6  # 确保非零
            k = min(self.top_k, len(scores))

        selected = sorted(scores, key=lambda x: scores[x], reverse=True)[:k]
        return selected

    def _optimize_weights_grid(self,
                               selected: List[str],
                               factor_dict: Dict[str, pd.DataFrame],
                               ret_df: pd.DataFrame,
                               val_dates: List) -> Dict[str, float]:
        """网格搜索最优权重 (在验证窗口上最大化 IC)."""
        n = len(selected)
        if n == 0:
            return {}
        if n == 1:
            return {selected[0]: 1.0}

        # Dirichlet 采样 + ICIR 先验
        best_ic = -np.inf
        best_w = {fid: 1.0 / n for fid in selected}
        rng = np.random.RandomState(42)

        # 生成候选权重: ICIR 比例 + Dirichlet 扰动
        n_candidates = min(200, 50 * n)
        for _ in range(n_candidates):
            raw = rng.dirichlet(np.ones(n) * 2.0)
            w = {fid: float(raw[i]) for i, fid in enumerate(selected)}
            ic = self._eval_weights(w, factor_dict, ret_df, val_dates)
            if ic > best_ic:
                best_ic = ic
                best_w = w.copy()

        return best_w

    def _optimize_weights_bayesian(self,
                                   selected: List[str],
                                   factor_dict: Dict[str, pd.DataFrame],
                                   ret_df: pd.DataFrame,
                                   val_dates: List) -> Dict[str, float]:
        """Bayesian 优化 (Optuna) 搜索最优权重."""
        n = len(selected)
        if n == 0:
            return {}
        if n == 1:
            return {selected[0]: 1.0}

        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            print("  Optuna 未安装, 回退到网格搜索")
            return self._optimize_weights_grid(selected, factor_dict, ret_df, val_dates)

        def objective(trial):
            raw = [trial.suggest_float(f"w_{i}", 0.01, 1.0) for i in range(n)]
            total = sum(raw)
            w = {fid: raw[i] / total for i, fid in enumerate(selected)}
            return self._eval_weights(w, factor_dict, ret_df, val_dates)

        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=self.opt_trials, show_progress_bar=False)

        best = study.best_params
        raw = [best[f"w_{i}"] for i in range(n)]
        total = sum(raw)
        return {fid: raw[i] / total for i, fid in enumerate(selected)}

    def _eval_weights(self,
                      weights: Dict[str, float],
                      factor_dict: Dict[str, pd.DataFrame],
                      ret_df: pd.DataFrame,
                      val_dates: List) -> float:
        """在验证日期上计算加权因子的平均 Rank IC."""
        ic_list = []
        for d in val_dates:
            score = self._combine_day(weights, factor_dict, d)
            if score is None or len(score) < 30:
                continue
            if d not in ret_df.index:
                continue
            r = ret_df.loc[d].dropna()
            common = score.index.intersection(r.index)
            if len(common) < 30:
                continue
            ic = float(score[common].rank().corr(r[common].rank()))
            if not np.isnan(ic):
                ic_list.append(ic)
        return float(np.mean(ic_list)) if ic_list else -1.0

    @staticmethod
    def _combine_day(weights: Dict[str, float],
                     factor_dict: Dict[str, pd.DataFrame],
                     date) -> Optional[pd.Series]:
        """单日加权组合: z-score + 加权求和."""
        score = None
        for fid, w in weights.items():
            if w < 1e-10 or fid not in factor_dict:
                continue
            fdf = factor_dict[fid]
            if date not in fdf.index:
                continue
            row = fdf.loc[date].dropna()
            mu, sigma = row.mean(), row.std()
            if sigma > 1e-10:
                row = (row - mu) / sigma
            row = row * w
            score = row if score is None else score.add(row, fill_value=0)
        return score

    def build_mega_alpha(self,
                         factor_dict: Dict[str, pd.DataFrame],
                         ic_dict: Dict[str, pd.Series],
                         ret_df: pd.DataFrame,
                         start_date: str,
                         end_date: str) -> pd.DataFrame:
        """
        构建完整的 Mega-Alpha 信号矩阵.

        Returns
        -------
        DataFrame(index=date, columns=stock) — Mega-Alpha 信号
        """
        # ── 预处理: 对负 IC 因子取反, 使所有因子方向一致 ──
        flipped = set()
        for fid in list(factor_dict.keys()):
            if fid in ic_dict:
                mean_ic = float(ic_dict[fid].mean())
                if mean_ic < 0:
                    factor_dict[fid] = -factor_dict[fid]
                    ic_dict[fid] = -ic_dict[fid]
                    flipped.add(fid)
        if flipped:
            print(f"  已翻转 {len(flipped)} 个负 IC 因子方向")

        all_dates = set()
        for fdf in factor_dict.values():
            all_dates.update(fdf.index.tolist())
        dates = sorted(d for d in all_dates
                       if pd.Timestamp(start_date) <= d <= pd.Timestamp(end_date))

        print(f"\n构建 Mega-Alpha: {len(dates)} 天, {len(factor_dict)} 因子")
        print(f"  动态选择 top-{self.top_k}, 再平衡频率={self.rebalance_freq}天")
        print(f"  优化方法={self.opt_method}, 验证窗口={self.val_window}天")

        t0 = time.time()
        rows = []

        for i, date in enumerate(dates):
            if i % 100 == 0:
                elapsed = time.time() - t0
                print(f"  进度: {i}/{len(dates)} ({elapsed:.0f}s)")

            # 是否需要再平衡 (重新选因子 + 优化权重)
            if self._days_since_rebal >= self.rebalance_freq:
                selected = self._select_top_k(ic_dict, factor_dict, date)
                if not selected:
                    self._days_since_rebal += 1
                    continue

                # 验证窗口: 当前日期之前的 val_window 天
                all_ret_dates = sorted(ret_df.index)
                prev_dates = [d for d in all_ret_dates if d < date]
                val_dates = prev_dates[-self.val_window:]

                if len(val_dates) >= 20:
                    if self.opt_method == "bayesian":
                        weights = self._optimize_weights_bayesian(
                            selected, factor_dict, ret_df, val_dates)
                    else:
                        weights = self._optimize_weights_grid(
                            selected, factor_dict, ret_df, val_dates)
                else:
                    # 数据不足, 用 ICIR 比例权重
                    icirs = {}
                    for fid in selected:
                        icirs[fid] = max(compute_ewma_icir(ic_dict[fid], date), 0.01)
                    total = sum(icirs.values())
                    weights = {k: v / total for k, v in icirs.items()}

                self._current_weights = weights
                self._current_selected = selected
                self._days_since_rebal = 0

                self._weight_history.append({
                    "date": str(date)[:10],
                    "n_factors": len(selected),
                    "weights": {k: round(v, 4) for k, v in weights.items()},
                })

            self._days_since_rebal += 1

            # 当日合成
            score = self._combine_day(self._current_weights, factor_dict, date)
            if score is not None and len(score) > 10:
                score.name = date
                rows.append(score)

        if not rows:
            print("ERROR: Mega-Alpha 为空")
            return pd.DataFrame()

        mega = pd.DataFrame(rows)
        mega.index.name = "date"
        elapsed = time.time() - t0
        print(f"\nMega-Alpha 构建完成: shape={mega.shape}, 耗时 {elapsed:.1f}s")
        return mega

    def get_weight_history(self) -> List[dict]:
        """返回权重变化历史 (用于分析)."""
        return self._weight_history


# =========================================================================
# 4. LightGBM Stacking (可选非线性修正)
# =========================================================================

def lgb_stack_correction(mega_alpha: pd.DataFrame,
                         factor_dict: Dict[str, pd.DataFrame],
                         ret_df: pd.DataFrame,
                         train_end: str,
                         selected_factors: List[str] = None) -> pd.DataFrame:
    """
    可选: 用 LightGBM 对线性 Mega-Alpha 做非线性修正.
    仅在因子数 >= 5 且数据充足时启用.
    """
    try:
        import lightgbm as lgb
    except ImportError:
        print("  LightGBM 未安装, 跳过 stacking")
        return mega_alpha

    if selected_factors is None or len(selected_factors) < 5:
        return mega_alpha

    print("\n  LightGBM stacking 修正...")
    # 构造训练矩阵
    train_dates = [d for d in ret_df.index if str(d)[:10] <= train_end]
    X_rows, y_rows = [], []

    for d in train_dates[-500:]:  # 最多用 500 天训练
        cols = {}
        for fid in selected_factors:
            if fid in factor_dict and d in factor_dict[fid].index:
                cols[fid] = factor_dict[fid].loc[d]
        if len(cols) < len(selected_factors) * 0.8:
            continue
        day_X = pd.DataFrame(cols).dropna()
        if d not in ret_df.index:
            continue
        day_y = ret_df.loc[d]
        common = day_X.index.intersection(day_y.dropna().index)
        if len(common) < 50:
            continue
        for fid in selected_factors:
            if fid not in day_X.columns:
                day_X[fid] = 0.0
        X_rows.append(day_X.loc[common, selected_factors].values)
        y_rows.append(day_y.loc[common].rank(pct=True).values)

    if len(X_rows) < 10:
        return mega_alpha

    X = np.vstack(X_rows).astype(np.float32)
    y = np.concatenate(y_rows).astype(np.float32)

    ds = lgb.Dataset(X, y, feature_name=selected_factors)
    params = {
        'objective': 'regression', 'metric': 'mse', 'num_leaves': 31,
        'max_depth': 6, 'learning_rate': 0.05, 'min_child_samples': 50,
        'subsample': 0.8, 'colsample_bytree': 0.8,
        'reg_alpha': 0.1, 'reg_lambda': 1.0, 'verbose': -1,
    }
    model = lgb.train(params, ds, num_boost_round=200)

    # 修正测试期信号
    corrected_rows = []
    for d in mega_alpha.index:
        if str(d)[:10] <= train_end:
            corrected_rows.append(mega_alpha.loc[d])
            continue
        cols = {}
        for fid in selected_factors:
            if fid in factor_dict and d in factor_dict[fid].index:
                cols[fid] = factor_dict[fid].loc[d]
        if not cols:
            corrected_rows.append(mega_alpha.loc[d])
            continue
        day_X = pd.DataFrame(cols).dropna()
        for fid in selected_factors:
            if fid not in day_X.columns:
                day_X[fid] = 0.0
        if len(day_X) < 30:
            corrected_rows.append(mega_alpha.loc[d])
            continue
        pred = model.predict(day_X[selected_factors].values.astype(np.float32))
        corrected = pd.Series(pred, index=day_X.index, name=d)
        corrected_rows.append(corrected)

    result = pd.DataFrame(corrected_rows)
    result.index = mega_alpha.index
    print(f"  Stacking 完成: shape={result.shape}")
    return result


# =========================================================================
# 5. 信号质量评估
# =========================================================================

def evaluate_signal(mega: pd.DataFrame, ret_df: pd.DataFrame,
                    start: str = None, end: str = None) -> dict:
    """计算 Mega-Alpha 的 IC / ICIR / IC+ 指标."""
    ic_list = []
    common_dates = mega.index.intersection(ret_df.index)
    for d in common_dates:
        if start and str(d)[:10] < start:
            continue
        if end and str(d)[:10] > end:
            continue
        f = mega.loc[d].dropna()
        r = ret_df.loc[d].dropna()
        common = f.index.intersection(r.index)
        if len(common) < 30:
            continue
        ic = float(f[common].rank().corr(r[common].rank()))
        if not np.isnan(ic):
            ic_list.append(ic)
    if not ic_list:
        return {"mean_IC": 0, "ICIR": 0, "IC_positive": 0, "n_days": 0}
    a = np.array(ic_list)
    return {
        "mean_IC": round(float(a.mean()), 4),
        "ICIR": round(float(a.mean() / (a.std() + 1e-10)), 4),
        "IC_positive": round(float((a > 0).mean()), 4),
        "n_days": len(a),
    }


# =========================================================================
# 6. 完整 Pipeline
# =========================================================================

def run_combination_pipeline(
    start_date: str = BACKTEST_START,
    end_date: str = BACKTEST_END,
    top_k: int = 15,
    opt_method: str = "bayesian",
    opt_trials: int = 20,
    use_lgb: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """
    完整因子组合流程:
      1. 加载因子池
      2. 加载收益率
      3. AlphaForge 动态组合
      4. (可选) LightGBM stacking
      5. 信号评估
      6. 保存结果

    Returns
    -------
    mega_alpha : DataFrame
    report : dict
    """
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"AlphaFactory — AlphaForge 动态因子组合")
    print(f"{'='*60}")

    # 1. 加载
    print("\n[1/5] 加载因子池...")
    factor_dict, ic_dict, registry = load_factor_pool()
    if not factor_dict:
        print("ERROR: 无可用因子")
        return pd.DataFrame(), {"error": "no factors"}

    print(f"\n[2/5] 加载收益率...")
    ret_df = load_returns()
    print(f"  收益率: {ret_df.shape}")

    # 2. 组合
    print(f"\n[3/5] AlphaForge 动态组合...")
    combiner = AlphaForgeCombiner(
        top_k=top_k,
        opt_method=opt_method,
        opt_trials=opt_trials,
        use_lgb_stack=use_lgb,
    )
    mega = combiner.build_mega_alpha(factor_dict, ic_dict, ret_df,
                                      start_date, end_date)
    if mega.empty:
        return pd.DataFrame(), {"error": "empty mega-alpha"}

    # 3. 可选 stacking
    if use_lgb and combiner._current_selected:
        mega = lgb_stack_correction(
            mega, factor_dict, ret_df,
            train_end=IC_TRAIN_END,
            selected_factors=combiner._current_selected,
        )

    # 4. 评估
    print(f"\n[4/5] 信号质量评估...")
    quality_all = evaluate_signal(mega, ret_df)
    quality_test = evaluate_signal(mega, ret_df, start=IC_TEST_START, end=IC_TEST_END)
    print(f"  全样本: IC={quality_all['mean_IC']:.4f}  ICIR={quality_all['ICIR']:.4f}  IC+={quality_all['IC_positive']:.1%}")
    print(f"  测试集: IC={quality_test['mean_IC']:.4f}  ICIR={quality_test['ICIR']:.4f}  IC+={quality_test['IC_positive']:.1%}")

    # 5. 保存
    print(f"\n[5/5] 保存结果...")
    VALIDATED_DIR.mkdir(parents=True, exist_ok=True)

    mega.to_parquet(VALIDATED_DIR / "mega_alpha.parquet")

    pred = mega.stack()
    pred.index.names = ["datetime", "instrument"]
    pred.name = "score"
    pred.to_pickle(VALIDATED_DIR / "pred.pkl")

    report = {
        "method": "AlphaForge_dynamic",
        "params": {
            "top_k": top_k, "opt_method": opt_method,
            "opt_trials": opt_trials, "use_lgb": use_lgb,
        },
        "n_factors_loaded": len(factor_dict),
        "n_ic_series": len(ic_dict),
        "signal_quality_all": quality_all,
        "signal_quality_test": quality_test,
        "mega_alpha_shape": list(mega.shape),
        "weight_changes": len(combiner.get_weight_history()),
    }

    with open(VALIDATED_DIR / "combination_report.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # 权重历史
    with open(VALIDATED_DIR / "weight_history.json", "w") as f:
        json.dump(combiner.get_weight_history(), f, indent=2)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"组合完成 ({elapsed:.1f}s)")
    print(f"  因子: {len(factor_dict)} 加载, top-{top_k} 动态选择")
    print(f"  IC={quality_test['mean_IC']:.4f}  ICIR={quality_test['ICIR']:.4f}")
    print(f"  输出: {VALIDATED_DIR}/mega_alpha.parquet")
    print(f"{'='*60}")

    return mega, report


# =========================================================================
# CLI
# =========================================================================
def main():
    ap = argparse.ArgumentParser(description="AlphaForge 动态因子组合")
    ap.add_argument("--start", default=BACKTEST_START)
    ap.add_argument("--end", default=BACKTEST_END)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--opt-method", choices=["bayesian", "grid"], default="bayesian")
    ap.add_argument("--opt-trials", type=int, default=50)
    ap.add_argument("--use-lgb", action="store_true")
    args = ap.parse_args()

    run_combination_pipeline(
        start_date=args.start, end_date=args.end,
        top_k=args.top_k, opt_method=args.opt_method,
        opt_trials=args.opt_trials, use_lgb=args.use_lgb,
    )


if __name__ == "__main__":
    main()
