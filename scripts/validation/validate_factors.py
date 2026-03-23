#!/usr/bin/env python3
"""
AlphaFactory — 因子验证引擎
============================
统一的因子/策略验证, 包含:
  1. DSR (Deflated Sharpe Ratio) — 多重检验校正
  2. CPCV (Combinatorial Purged Cross-Validation) — 过拟合概率
  3. 综合评分 + 因子池更新

基于:
  - Bailey & Lopez de Prado (2014): DSR
  - Lopez de Prado (2018): CPCV ("Advances in Financial Machine Learning" Ch.12)

用法:
    python scripts/validation/validate_factors.py
    python scripts/validation/validate_factors.py --start 2020-01-01 --dsr-threshold 0.5
"""
import argparse
import json
import logging
import os
import sys
import glob
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("validate_factors")


# =========================================================================
# 1. Deflated Sharpe Ratio (DSR)
# =========================================================================

def probabilistic_sharpe_ratio(observed_sr: float, benchmark_sr: float,
                                n_obs: int, skewness: float = 0.0,
                                kurtosis: float = 3.0) -> float:
    """PSR = Φ((SR_obs - SR_bench) / σ(SR))."""
    if n_obs <= 1:
        return 0.0
    sr_std = np.sqrt(
        (1.0 - skewness * observed_sr +
         (kurtosis - 1.0) / 4.0 * observed_sr ** 2) / (n_obs - 1)
    )
    if sr_std < 1e-10:
        return 1.0 if observed_sr > benchmark_sr else 0.0
    z = (observed_sr - benchmark_sr) / sr_std
    return float(stats.norm.cdf(z))


def expected_max_sr(n_trials: int, n_obs: int,
                    skewness: float = 0.0, kurtosis: float = 3.0) -> float:
    """零假设下 N 次试验中最大 SR 的期望值."""
    if n_trials <= 1:
        return 0.0
    gamma = 0.5772156649  # Euler-Mascheroni
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    sr_max = (1.0 - gamma) * z1 + gamma * z2
    sr_std = np.sqrt(
        (1.0 - skewness * sr_max +
         (kurtosis - 1.0) / 4.0 * sr_max ** 2) / max(n_obs - 1, 1)
    )
    return sr_max * sr_std


def deflated_sharpe_ratio(observed_sr: float, sr_list: list,
                          n_obs: int, skewness: float = 0.0,
                          kurtosis: float = 3.0) -> dict:
    """
    DSR: 校正多重检验后的 Sharpe Ratio 显著性.

    Returns
    -------
    {"dsr": float, "psr": float, "expected_max_sr": float}
    """
    n_trials = len(sr_list) if sr_list else 1
    sr_max = expected_max_sr(n_trials, n_obs, skewness, kurtosis)
    psr = probabilistic_sharpe_ratio(observed_sr, 0.0, n_obs, skewness, kurtosis)
    dsr = probabilistic_sharpe_ratio(observed_sr, sr_max, n_obs, skewness, kurtosis)
    return {"dsr": dsr, "psr": psr, "expected_max_sr": sr_max,
            "n_trials": n_trials, "observed_sr": observed_sr}


# =========================================================================
# 2. CPCV (Combinatorial Purged Cross-Validation)
# =========================================================================

class CombinatorialPurgedCV:
    """组合式清除交叉验证."""

    def __init__(self, n_splits: int = 10, n_test_splits: int = 2,
                 purge_window: int = 5, embargo_pct: float = 0.01):
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.purge_window = purge_window
        self.embargo_pct = embargo_pct
        self.n_combinations = len(list(combinations(range(n_splits), n_test_splits)))

    def split(self, n_samples: int):
        indices = np.arange(n_samples)
        fold_boundaries = np.array_split(indices, self.n_splits)
        embargo_size = max(1, int(n_samples * self.embargo_pct))

        for test_folds in combinations(range(self.n_splits), self.n_test_splits):
            test_set = set(test_folds)
            train_folds = [i for i in range(self.n_splits) if i not in test_set]
            test_indices = np.concatenate([fold_boundaries[i] for i in test_folds])

            train_indices_list = []
            for tf in train_folds:
                fold_idx = fold_boundaries[tf]
                purged = self._purge_fold(fold_idx, test_folds, fold_boundaries, embargo_size)
                if len(purged) > 0:
                    train_indices_list.append(purged)

            if train_indices_list:
                yield np.concatenate(train_indices_list), test_indices

    def _purge_fold(self, fold_idx, test_folds, fold_boundaries, embargo_size):
        remove = set()
        for tf in test_folds:
            test_start = fold_boundaries[tf][0]
            test_end = fold_boundaries[tf][-1]
            for idx in fold_idx:
                if test_start - self.purge_window <= idx < test_start:
                    remove.add(idx)
                if test_end < idx <= test_end + embargo_size:
                    remove.add(idx)
        return np.array([i for i in fold_idx if i not in remove])


def cpcv_validate(factor_df: pd.DataFrame, ret_df: pd.DataFrame,
                  n_splits: int = 10, n_test_splits: int = 2,
                  purge_window: int = 5, embargo_pct: float = 0.01,
                  min_ic: float = 0.02) -> dict:
    """
    CPCV 验证: 检查因子稳健性和过拟合概率.

    Returns
    -------
    {"mean_ic": float, "pbo": float, "passed": bool, ...}
    """
    common_dates = factor_df.index.intersection(ret_df.index)
    common_stocks = factor_df.columns.intersection(ret_df.columns)
    fv = factor_df.loc[common_dates, common_stocks]
    rv = ret_df.loc[common_dates, common_stocks]

    n_dates = len(common_dates)
    if n_dates < 100:
        return {"mean_ic": 0, "pbo": 1.0, "passed": False, "n_combinations": 0,
                "reason": "数据不足"}

    cpcv = CombinatorialPurgedCV(n_splits, n_test_splits, purge_window, embargo_pct)
    ic_per_combo = []

    for train_idx, test_idx in cpcv.split(n_dates):
        test_f = fv.iloc[test_idx]
        test_r = rv.iloc[test_idx]
        ic_list = []
        for t in range(len(test_f)):
            f = test_f.iloc[t].dropna()
            r = test_r.iloc[t].dropna()
            common = f.index.intersection(r.index)
            if len(common) < 30:
                continue
            ic = f[common].rank().corr(r[common].rank())
            if not np.isnan(ic):
                ic_list.append(ic)
        ic_per_combo.append(np.mean(ic_list) if ic_list else 0.0)

    ic_arr = np.array(ic_per_combo)
    pbo = float(np.mean(ic_arr < 0))

    return {
        "mean_ic": float(np.mean(ic_arr)),
        "std_ic": float(np.std(ic_arr)),
        "min_ic": float(np.min(ic_arr)),
        "max_ic": float(np.max(ic_arr)),
        "pbo": pbo,
        "n_combinations": len(ic_arr),
        "passed": float(np.mean(ic_arr)) >= min_ic and pbo < 0.5,
    }


# =========================================================================
# 3. 完整验证管线
# =========================================================================

def validate_mega_alpha(
    mega_alpha_path: str = None,
    start_time: str = "2020-01-01",
    end_time: str = "2025-06-30",
    dsr_threshold: float = 0.5,
) -> dict:
    """
    验证 Mega-Alpha 信号质量:
      1. IC / ICIR 统计
      2. DSR 检验
      3. CPCV 稳健性检查
      4. 多空收益分析

    Returns
    -------
    完整验证报告 dict
    """
    from config.settings import VALIDATED_DIR

    print(f"\n{'='*60}")
    print("AlphaFactory — Mega-Alpha 验证")
    print(f"{'='*60}")

    # 加载 Mega-Alpha
    if mega_alpha_path is None:
        mega_alpha_path = str(VALIDATED_DIR / "mega_alpha.parquet")
    if not os.path.exists(mega_alpha_path):
        print(f"ERROR: {mega_alpha_path} 不存在, 请先运行组合引擎")
        return {"error": "mega_alpha not found"}

    mega = pd.read_parquet(mega_alpha_path)
    print(f"  Mega-Alpha: {mega.shape}")

    # 加载收益率
    from evaluation.ic_evaluator import load_all_fields
    _, ret_df = load_all_fields()
    mask = (ret_df.index >= pd.Timestamp(start_time)) & (ret_df.index <= pd.Timestamp(end_time))
    ret_df = ret_df[mask]

    # ── Step 1: IC 统计 ──
    print(f"\n[1/4] IC 统计...")
    ic_list = []
    ls_returns = []
    common_dates = mega.index.intersection(ret_df.index)

    for d in common_dates:
        f = mega.loc[d].dropna()
        r = ret_df.loc[d].dropna()
        common = f.index.intersection(r.index)
        if len(common) < 30:
            continue
        ic = float(f[common].rank().corr(r[common].rank()))
        if not np.isnan(ic):
            ic_list.append((d, ic))
        # 多空收益
        n = len(common)
        top_n = max(n // 5, 1)
        ranked = f[common].rank(ascending=False)
        long_idx = ranked[ranked <= top_n].index
        short_idx = ranked[ranked > n - top_n].index
        ls_ret = r[long_idx].mean() - r[short_idx].mean()
        if not np.isnan(ls_ret):
            ls_returns.append((d, ls_ret))

    ic_series = pd.Series(dict(ic_list))
    ls_series = pd.Series(dict(ls_returns))

    ic_stats = {
        "mean_IC": round(float(ic_series.mean()), 4),
        "ICIR": round(float(ic_series.mean() / (ic_series.std() + 1e-10)), 4),
        "IC_positive": round(float((ic_series > 0).mean()), 4),
        "IC_std": round(float(ic_series.std()), 4),
        "n_days": len(ic_series),
    }
    print(f"  IC={ic_stats['mean_IC']:.4f}  ICIR={ic_stats['ICIR']:.4f}  IC+={ic_stats['IC_positive']:.1%}")

    # ── Step 2: DSR ──
    print(f"\n[2/4] DSR 检验...")
    ls_arr = ls_series.values
    if len(ls_arr) > 30:
        ls_sr = float(ls_arr.mean() / (ls_arr.std() + 1e-10) * np.sqrt(252))
        dsr_result = deflated_sharpe_ratio(
            observed_sr=ls_sr,
            sr_list=[ls_sr],  # 单策略, n_trials=1
            n_obs=len(ls_arr),
            skewness=float(stats.skew(ls_arr)),
            kurtosis=float(stats.kurtosis(ls_arr, fisher=False)),
        )
        print(f"  多空 SR={ls_sr:.3f}  PSR={dsr_result['psr']:.4f}  DSR={dsr_result['dsr']:.4f}")
    else:
        dsr_result = {"dsr": 0, "psr": 0, "note": "数据不足"}

    # ── Step 3: CPCV ──
    print(f"\n[3/4] CPCV 验证...")
    cpcv_result = cpcv_validate(mega, ret_df, n_splits=10, n_test_splits=2)
    print(f"  CPCV mean_IC={cpcv_result['mean_ic']:.4f}  PBO={cpcv_result['pbo']:.2f}  "
          f"passed={cpcv_result['passed']}")

    # ── Step 4: 多空收益分析 ──
    print(f"\n[4/4] 多空收益分析...")
    if len(ls_arr) > 0:
        ann_ret = float(ls_arr.mean() * 252)
        ann_vol = float(ls_arr.std() * np.sqrt(252))
        sharpe = ann_ret / (ann_vol + 1e-10)
        cum_ret = float(np.prod(1 + ls_arr) - 1)
        cum_series = pd.Series(np.cumprod(1 + ls_arr))
        max_dd = float((cum_series / cum_series.cummax() - 1).min())
        ls_stats = {
            "annualized_return": round(ann_ret, 4),
            "annualized_volatility": round(ann_vol, 4),
            "sharpe_ratio": round(sharpe, 4),
            "cumulative_return": round(cum_ret, 4),
            "max_drawdown": round(max_dd, 4),
            "n_days": len(ls_arr),
        }
        print(f"  年化收益={ann_ret:.2%}  Sharpe={sharpe:.3f}  最大回撤={max_dd:.2%}")
    else:
        ls_stats = {"error": "no long-short returns"}

    # ── 保存报告 ──
    report = {
        "ic_statistics": ic_stats,
        "dsr": {k: round(v, 4) if isinstance(v, float) else v
                for k, v in dsr_result.items()},
        "cpcv": {k: round(v, 4) if isinstance(v, float) else v
                 for k, v in cpcv_result.items() if k != "ic_per_combo"},
        "long_short": ls_stats,
        "verdict": "PASS" if (
            ic_stats["mean_IC"] > 0.02 and
            ic_stats["ICIR"] > 0.5 and
            cpcv_result["passed"]
        ) else "NEEDS_REVIEW",
    }

    out_dir = os.path.join(PROJECT_ROOT, "factors", "validated")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"验证结论: {report['verdict']}")
    print(f"报告: {out_dir}/validation_report.json")
    print(f"{'='*60}")

    return report


# =========================================================================
# CLI
# =========================================================================
def main():
    ap = argparse.ArgumentParser(description="AlphaFactory 因子验证")
    ap.add_argument("--mega-alpha", default=None, help="Mega-Alpha parquet 路径")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2025-06-30")
    ap.add_argument("--dsr-threshold", type=float, default=0.5)
    args = ap.parse_args()

    validate_mega_alpha(
        mega_alpha_path=args.mega_alpha,
        start_time=args.start,
        end_time=args.end,
        dsr_threshold=args.dsr_threshold,
    )


if __name__ == "__main__":
    main()
