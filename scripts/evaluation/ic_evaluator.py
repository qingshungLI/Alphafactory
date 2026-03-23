#!/usr/bin/env python3
"""
AlphaFactory — 统一因子 IC 批量评估引擎
========================================
支持所有通道 (A/B/C/D) 的因子表达式 IC 评估.
合并原 evaluate_all_factors.py 与 evaluate_channel_d.py 的功能.

用法:
    # 评估所有通道
    python scripts/evaluation/ic_evaluator.py

    # 仅评估指定通道
    python scripts/evaluation/ic_evaluator.py --channel channel_b

    # 指定数据日期
    python scripts/evaluation/ic_evaluator.py --test-start 2023-01-01
"""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

QLIB_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "qlib_binary")

# ── 日期段 (可被 CLI 覆盖) ────────────────────────────────
TRAIN_START = "2016-06-01"
TRAIN_END   = "2021-12-31"
TEST_START  = "2022-01-01"
TEST_END    = "2024-12-31"


# ── 1. Qlib Binary 数据加载 ──────────────────────────────
def load_qlib_field(field_name: str) -> pd.DataFrame:
    """读取 Qlib binary 的一个 field, 返回 DataFrame (index=date, columns=stock)."""
    feat_dir = os.path.join(QLIB_DATA_DIR, "features")
    cal_path = os.path.join(QLIB_DATA_DIR, "calendars", "day.txt")

    if not os.path.exists(cal_path):
        raise FileNotFoundError(f"日历文件不存在: {cal_path}")

    with open(cal_path) as f:
        calendar = [line.strip() for line in f if line.strip()]
    cal_dates = pd.to_datetime(calendar)

    result = {}
    if not os.path.exists(feat_dir):
        raise FileNotFoundError(f"特征目录不存在: {feat_dir}")

    for stock_dir in sorted(os.listdir(feat_dir)):
        bin_path = os.path.join(feat_dir, stock_dir, f"{field_name}.day.bin")
        if not os.path.exists(bin_path):
            continue
        data = np.fromfile(bin_path, dtype="<f")
        n = len(data)
        if n > len(cal_dates):
            data = data[-len(cal_dates):]
            n = len(cal_dates)
        dates = cal_dates[-n:]
        result[stock_dir] = pd.Series(data, index=dates, name=stock_dir)

    df = pd.DataFrame(result)
    df.index.name = "datetime"
    return df


def load_all_fields() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """加载全部价量数据 + 计算 label (次日收益)."""
    print("  加载 Qlib 数据...")
    fields = {}
    for f in ["open", "close", "high", "low", "volume", "vwap"]:
        try:
            fields[f"${f}"] = load_qlib_field(f)
            print(f"    ${f}: {fields[f'${f}'].shape}")
        except FileNotFoundError:
            print(f"    ${f}: 不存在, 跳过")

    if "$close" not in fields:
        raise RuntimeError("必须有 $close 数据")

    close = fields["$close"]
    label = close.shift(-1) / close - 1
    label = label.iloc[:-1]
    print(f"    Label (fwd_ret): {label.shape}")
    return fields, label


# ── 2. Rank IC 计算 ──────────────────────────────────────
def calc_rank_ic_series(factor_df: pd.DataFrame,
                        label_df: pd.DataFrame,
                        min_stocks: int = 30) -> pd.Series:
    """逐日 Rank IC (Spearman), 返回 IC 时间序列."""
    common_dates = factor_df.index.intersection(label_df.index)
    common_stocks = factor_df.columns.intersection(label_df.columns)

    factor_aligned = factor_df.loc[common_dates, common_stocks]
    label_aligned = label_df.loc[common_dates, common_stocks]

    ic_list = []
    for dt in common_dates:
        fv = factor_aligned.loc[dt].dropna()
        lv = label_aligned.loc[dt].dropna()
        common = fv.index.intersection(lv.index)
        if len(common) < min_stocks:
            continue
        corr, _ = stats.spearmanr(fv.loc[common], lv.loc[common])
        if not np.isnan(corr):
            ic_list.append((dt, corr))

    return pd.Series(dict(ic_list)) if ic_list else pd.Series(dtype=float)


# ── 3. 评估单因子 ────────────────────────────────────────
def evaluate_factor(expr: str, evaluator, label: pd.DataFrame,
                    train_start=TRAIN_START, train_end=TRAIN_END,
                    test_start=TEST_START, test_end=TEST_END) -> dict:
    """评估单个因子, 返回 IC 指标 dict (含 ic_series 和 factor_df)."""
    try:
        factor_df = evaluator.evaluate(expr)
    except Exception as e:
        return {"error": str(e)}

    ic_series = calc_rank_ic_series(factor_df, label)
    if len(ic_series) == 0:
        return {"error": "no valid IC values"}

    mean_ic = ic_series.mean()
    ic_std = ic_series.std()
    icir = mean_ic / ic_std if ic_std > 0 else 0.0

    train_mask = (ic_series.index >= train_start) & (ic_series.index <= train_end)
    test_mask = (ic_series.index >= test_start) & (ic_series.index <= test_end)

    train_ic = ic_series[train_mask].mean() if train_mask.sum() > 0 else np.nan
    test_ic = ic_series[test_mask].mean() if test_mask.sum() > 0 else np.nan
    train_icir = (ic_series[train_mask].mean() / ic_series[train_mask].std()
                  if train_mask.sum() > 10 and ic_series[train_mask].std() > 0 else 0.0)
    test_icir = (ic_series[test_mask].mean() / ic_series[test_mask].std()
                 if test_mask.sum() > 10 and ic_series[test_mask].std() > 0 else 0.0)

    mid = len(ic_series) // 2
    ic_decay = ic_series.iloc[mid:].mean() - ic_series.iloc[:mid].mean()

    return {
        "mean_ic": round(float(mean_ic), 6),
        "ic_std": round(float(ic_std), 6),
        "icir": round(float(icir), 4),
        "train_ic": round(float(train_ic), 6),
        "train_icir": round(float(train_icir), 4),
        "test_ic": round(float(test_ic), 6),
        "test_icir": round(float(test_icir), 4),
        "ic_decay": round(float(ic_decay), 6),
        "n_valid_days": int(len(ic_series)),
        "ic_series": ic_series,
        "factor_df": factor_df,
    }


# ── 4. 批量评估 ──────────────────────────────────────────
def batch_evaluate(channel_filter: str = None,
                   zoo_dir: str = None,
                   save_ic: bool = True) -> pd.DataFrame:
    """
    批量评估因子池中因子的 IC, 更新 registry.

    Parameters
    ----------
    channel_filter : str, optional
        仅评估指定通道 (channel_a/channel_b/channel_c/channel_d)
    zoo_dir : str, optional
    save_ic : bool
        是否保存 IC 序列 parquet

    Returns
    -------
    DataFrame: 评估结果
    """
    from factor_pool import _load_registry, _save_registry

    zoo_dir = zoo_dir or os.path.join(PROJECT_ROOT, "factors", "zoo")

    print("=" * 70)
    print("AlphaFactory 全渠道因子 IC 批量评估")
    print("=" * 70)

    fields, label = load_all_fields()

    from evaluation.expression_eval import ExpressionEvaluator
    evaluator = ExpressionEvaluator(fields)

    registry = _load_registry(zoo_dir)

    def need_eval(r):
        # 没有标记过 icir 或 has_ic_series 的，认为需要评估
        if r.get("status") != "active":
            return False
        if r.get("has_ic_series"):
            return False
        # 有些老记录可能没有 has_ic_series 字段，但有 icir，也跳过
        if "icir" in r:
            return False
        return True

    if channel_filter:
        targets = [r for r in registry
                   if r.get("channel") == channel_filter and need_eval(r)]
        print(f"\n待评估: {len(targets)} 个 {channel_filter} 因子 (仅未评估)")
    else:
        targets = [r for r in registry if need_eval(r)]
        print(f"\n待评估: {len(targets)} 个活跃未评估因子")

    results = []
    success, fail = 0, 0

    for i, rec in enumerate(targets):
        expr = rec.get("expression", "")
        fid = rec["factor_id"]
        short = expr[:50] + "..." if len(expr) > 50 else expr
        print(f"\n[{i+1}/{len(targets)}] {fid}: {short}")

        metrics = evaluate_factor(expr, evaluator, label)
        if "error" in metrics:
            print(f"  ❌ 失败: {metrics['error']}")
            fail += 1
            continue

        ic_series = metrics.pop("ic_series")
        factor_df = metrics.pop("factor_df", None)
        print(f"  ✅ mean_IC={metrics['mean_ic']:.4f}  ICIR={metrics['icir']:.3f}  "
              f"train_IC={metrics['train_ic']:.4f}  test_IC={metrics['test_ic']:.4f}  "
              f"decay={metrics['ic_decay']:.4f}")

        # 更新 registry
        for r in registry:
            if r["factor_id"] == fid:
                r.update(metrics)
                r["has_values"] = True
                r["has_ic_series"] = True
                break

        # 保存 IC 序列
        if save_ic:
            ic_path = os.path.join(zoo_dir, f"{fid}_ic.parquet")
            ic_series.to_frame("rank_ic").to_parquet(ic_path)

        # 保存因子值 (确保 combine_factors 能读到)
        if factor_df is not None:
            val_path = os.path.join(zoo_dir, f"{fid}.parquet")
            if not os.path.exists(val_path):
                factor_df.to_parquet(val_path)

        results.append({"factor_id": fid, **metrics})
        success += 1

    _save_registry(registry, zoo_dir)

    print(f"\n{'='*70}")
    print(f"评估完成: {success} 成功, {fail} 失败")

    if results:
        df = pd.DataFrame(results)
        df = df.sort_values("test_ic", key=abs, ascending=False)
        print(f"\nTop 20 因子 (by |test_IC|):")
        for i, row in df.head(20).iterrows():
            print(f"  {row['factor_id']:22s}  "
                  f"mean_IC={row['mean_ic']:>7.4f}  test_IC={row['test_ic']:>7.4f}  "
                  f"ICIR={row['icir']:>6.3f}")

        summary_path = os.path.join(PROJECT_ROOT, "ic_evaluation_results.json")
        df.to_json(summary_path, orient="records", indent=2)
        print(f"\n结果已保存: {summary_path}")
        return df

    return pd.DataFrame()


# ── CLI ───────────────────────────────────────────────────
def main():
    global TEST_START, TEST_END
    import argparse
    ap = argparse.ArgumentParser(description="AlphaFactory IC 批量评估")
    ap.add_argument("--channel", default=None, help="仅评估指定通道")
    ap.add_argument("--test-start", default=TEST_START)
    ap.add_argument("--test-end", default=TEST_END)
    ap.add_argument("--no-save-ic", action="store_true")
    args = ap.parse_args()

    TEST_START = args.test_start
    TEST_END = args.test_end

    batch_evaluate(channel_filter=args.channel, save_ic=not args.no_save_ic)


if __name__ == "__main__":
    main()
