#!/usr/bin/env python3
"""
AlphaFactory — 三层因子筛选漏斗
================================
Layer 1: IC / ICIR 硬阈值过滤
Layer 2: 训练期→测试期 IC 衰减检测
Layer 3: 基于 IC 序列相关性的层次聚类去重

输入: factors/zoo/registry.json  (80+ 因子)
输出: factors/validated/screened_whitelist.json  (15-20 因子)

用法:
    python scripts/factor_screening.py
    python scripts/factor_screening.py --min-ic 0.01 --min-icir 0.03
"""
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from config.settings import (
    ZOO_DIR, VALIDATED_DIR, PROJECT_ROOT,
    SCREEN_MIN_ABS_IC, SCREEN_MIN_ABS_ICIR,
    SCREEN_MAX_DECAY, SCREEN_CORR_THRESH,
)

# Channel B 的外部 IC 评估文件
IC_EVAL_B   = PROJECT_ROOT / "alphagen_ic_evaluation.json"
PROXY_EVAL_D = PROJECT_ROOT / "channel_d_proxy_evaluation.json"


# =========================================================================
# Registry 加载（兼容 list / dict 两种格式）
# =========================================================================
def load_registry() -> dict:
    """
    加载 registry.json，统一返回 {factor_id: meta_dict}。
    兼容两种历史格式:
      - list: [{"factor_id": "xxx", ...}, ...]
      - dict: {"xxx": {...}, ...}
    """
    reg_path = ZOO_DIR / "registry.json"
    if not reg_path.exists():
        raise FileNotFoundError(f"registry.json not found: {reg_path}")

    with open(reg_path) as f:
        data = json.load(f)

    if isinstance(data, list):
        return {item["factor_id"]: item for item in data if "factor_id" in item}
    if isinstance(data, dict):
        return data
    raise ValueError(f"registry.json 格式不支持: {type(data)}")


def _load_json_safe(path: Path) -> list:
    """安全加载 JSON，返回 list。"""
    if not path.exists():
        return []
    with open(path) as f:
        data = json.load(f)
    return data if isinstance(data, list) else list(data.values())


# =========================================================================
# 辅助 IC 加载
# =========================================================================
def load_channel_b_ic() -> dict:
    """Channel B (AlphaGen) 的 IC 评估结果。"""
    items = _load_json_safe(IC_EVAL_B)
    result = {}
    for item in items:
        fid = item.get("factor_id", "")
        result[fid] = {
            "mean_IC": item.get("mean_IC", item.get("train_IC", 0)),
            "test_IC": item.get("test_IC", item.get("mean_IC", 0)),
            "ICIR":    item.get("ICIR", item.get("icir", 0)),
        }
    return result


def load_channel_d_proxy() -> dict:
    """Channel D 的 proxy 评估结果。"""
    items = _load_json_safe(PROXY_EVAL_D)
    result = {}
    for item in items:
        fid = item.get("factor_id", "")
        score = item.get("proxy_score", item.get("score", 0)) or 0
        result[fid] = {"proxy_score": score, "mean_IC": score,
                       "test_IC": score, "ICIR": score}
    return result


# =========================================================================
# Layer 1: 硬阈值过滤
# =========================================================================
def layer1_hard_filter(
    registry: dict,
    b_ic: dict,
    d_proxy: dict,
    min_abs_ic: float = SCREEN_MIN_ABS_IC,
    min_abs_icir: float = SCREEN_MIN_ABS_ICIR,
) -> list:
    """按 IC / ICIR 绝对值过滤，Channel D 用较低阈值。"""
    passed, n_fail = [], 0

    for fid, meta in registry.items():
        channel = meta.get("channel", "")

        # 根据通道来源选取最佳 IC / ICIR
        if channel == "channel_b" and fid in b_ic:
            mean_ic = b_ic[fid].get("mean_IC", 0) or 0
            test_ic = b_ic[fid].get("test_IC", mean_ic) or 0
            icir    = b_ic[fid].get("ICIR", 0) or 0
        elif channel == "channel_d" and fid in d_proxy:
            score = d_proxy[fid].get("proxy_score", 0) or 0
            mean_ic = test_ic = icir = score
        else:
            mean_ic = meta.get("mean_ic", meta.get("rank_ic", 0)) or 0
            test_ic = meta.get("test_ic", mean_ic) or 0
            icir    = meta.get("icir", 0) or 0

        # Channel C/D 用宽松阈值 (GP因子 / RD-Agent模板因子)
        if channel in ("channel_c", "channel_d"):
            threshold_ic = 0.01
            if abs(mean_ic) >= threshold_ic:
                passed.append(_build_candidate(fid, channel, mean_ic, test_ic, icir, meta, is_proxy=True))
            else:
                n_fail += 1
            continue

        # 通用阈值
        if abs(mean_ic) >= min_abs_ic and abs(icir) >= min_abs_icir:
            passed.append(_build_candidate(fid, channel, mean_ic, test_ic, icir, meta))
        else:
            n_fail += 1

    print(f"Layer 1: passed={len(passed)}, filtered={n_fail}")
    return passed


def _build_candidate(fid, channel, mean_ic, test_ic, icir, meta, is_proxy=False):
    return {
        "factor_id":  fid,
        "channel":    channel,
        "mean_IC":    mean_ic,
        "test_IC":    test_ic,
        "ICIR":       icir,
        "expression": meta.get("expression", ""),
        "is_proxy":   is_proxy,
    }


# =========================================================================
# Layer 2: 衰减检测
# =========================================================================
def layer2_decay_check(candidates: list, max_decay_ratio: float = SCREEN_MAX_DECAY) -> list:
    """
    过滤训练期→测试期 IC 方向翻转或衰减幅度过大的因子。
    proxy 因子（Channel D）无训练/测试区分，直接放行。
    """
    passed = []
    for item in candidates:
        if item.get("is_proxy"):
            passed.append(item)
            continue

        train_ic, test_ic = item["mean_IC"], item["test_IC"]
        # 方向翻转
        if train_ic != 0 and test_ic != 0 and np.sign(train_ic) != np.sign(test_ic):
            print(f"  decay(flip): {item['factor_id']}  train={train_ic:.4f} test={test_ic:.4f}")
            continue
        # 衰减幅度
        if abs(train_ic) > 1e-6:
            decay = 1.0 - abs(test_ic) / abs(train_ic)
            if decay > max_decay_ratio:
                print(f"  decay({decay:.0%}): {item['factor_id']}")
                continue
        passed.append(item)

    print(f"Layer 2: passed={len(passed)}, filtered={len(candidates) - len(passed)}")
    return passed


# =========================================================================
# Layer 3: 层次聚类去重
# =========================================================================
def layer3_dedup_cluster(candidates: list, corr_threshold: float = SCREEN_CORR_THRESH) -> list:
    """
    基于 IC 时间序列的相关性做层次聚类，同簇内只保留 ICIR 最高的因子。
    若 IC 文件不足则退化为表达式前缀去重。
    """
    if len(candidates) <= 1:
        return candidates

    # 加载 IC 序列
    ic_series = {}
    for item in candidates:
        fid = item["factor_id"]
        ic_path = ZOO_DIR / f"{fid}_ic.parquet"
        if ic_path.exists():
            try:
                ic_s = pd.read_parquet(ic_path).squeeze()
                ic_series[fid] = ic_s
            except Exception:
                pass

    # IC 文件不足 → 表达式去重
    if len(ic_series) < 2:
        print("Layer 3: IC 序列不足, 退化为表达式去重")
        seen, result = set(), []
        for item in sorted(candidates, key=lambda x: abs(x["ICIR"]), reverse=True):
            key = item["expression"][:50]
            if key not in seen:
                seen.add(key)
                result.append(item)
        print(f"Layer 3: passed={len(result)}, filtered={len(candidates) - len(result)}")
        return result

    # 构造相关矩阵 → 距离矩阵 → 层次聚类
    fids_with_ic = list(ic_series.keys())
    ic_df = pd.DataFrame(ic_series).fillna(0)
    corr_mat = ic_df.corr().fillna(0)
    dist = (1 - corr_mat.abs()).clip(lower=0)
    np.fill_diagonal(dist.values, 0)

    condensed = squareform(dist.values, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=1 - corr_threshold, criterion="distance")

    # 同簇取 ICIR 最高
    fid_to_label = dict(zip(fids_with_ic, labels))
    cluster_map: dict[int, list] = {}
    for item in candidates:
        lbl = fid_to_label.get(item["factor_id"])
        if lbl is not None:
            cluster_map.setdefault(lbl, []).append(item)

    selected = []
    for cluster_items in cluster_map.values():
        best = max(cluster_items, key=lambda x: abs(x["ICIR"]))
        selected.append(best)

    # 没有 IC 序列的因子直接保留
    clustered_fids = {item["factor_id"] for items in cluster_map.values() for item in items}
    for item in candidates:
        if item["factor_id"] not in clustered_fids:
            selected.append(item)

    print(f"Layer 3: passed={len(selected)}, filtered={len(candidates) - len(selected)}")
    return selected


# =========================================================================
# 主入口
# =========================================================================
def screen_factors(config: dict = None) -> list:
    """
    运行完整三层筛选漏斗。

    Parameters
    ----------
    config : dict, optional
        覆盖默认参数: min_abs_ic, min_abs_icir, max_decay_ratio, corr_threshold

    Returns
    -------
    list[dict] — 按 |ICIR| 降序排列的白名单因子
    """
    config = config or {}
    min_abs_ic   = config.get("min_abs_ic",      SCREEN_MIN_ABS_IC)
    min_abs_icir = config.get("min_abs_icir",     SCREEN_MIN_ABS_ICIR)
    max_decay    = config.get("max_decay_ratio",  SCREEN_MAX_DECAY)
    corr_thresh  = config.get("corr_threshold",   SCREEN_CORR_THRESH)

    print("=== Factor Screening ===")
    registry = load_registry()
    print(f"Total in pool: {len(registry)}")

    b_ic = load_channel_b_ic()
    d_proxy = load_channel_d_proxy()
    print(f"Channel B IC: {len(b_ic)}, Channel D proxy: {len(d_proxy)}")

    # 三层漏斗
    l1 = layer1_hard_filter(registry, b_ic, d_proxy, min_abs_ic, min_abs_icir)
    l2 = layer2_decay_check(l1, max_decay)
    l3 = layer3_dedup_cluster(l2, corr_thresh)

    # 按 ICIR 排序并保存
    whitelist = sorted(l3, key=lambda x: abs(x["ICIR"]), reverse=True)

    whitelist_path = VALIDATED_DIR / "screened_whitelist.json"
    with open(whitelist_path, "w") as f:
        json.dump(whitelist, f, indent=2, ensure_ascii=False)

    # 保存筛选报告
    channel_dist = {}
    for item in whitelist:
        ch = item["channel"]
        channel_dist[ch] = channel_dist.get(ch, 0) + 1

    report = {
        "total_input":      len(registry),
        "after_layer1":     len(l1),
        "after_layer2":     len(l2),
        "after_layer3":     len(l3),
        "final_count":      len(whitelist),
        "channel_distribution": channel_dist,
    }
    with open(VALIDATED_DIR / "screening_report.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # 打印摘要
    print(f"\n=== Screening Result: {len(registry)} → {len(whitelist)} ===")
    print(f"Channels: {channel_dist}")
    for i, item in enumerate(whitelist[:20]):
        tag = " [proxy]" if item.get("is_proxy") else ""
        print(f"  {i+1:2d}. [{item['channel']}] {item['factor_id']}"
              f"  IC={item['mean_IC']:+.4f}  ICIR={item['ICIR']:+.4f}{tag}")

    return whitelist


# =========================================================================
# CLI
# =========================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AlphaFactory 三层因子筛选")
    ap.add_argument("--min-ic",   type=float, default=SCREEN_MIN_ABS_IC)
    ap.add_argument("--min-icir", type=float, default=SCREEN_MIN_ABS_ICIR)
    ap.add_argument("--max-decay", type=float, default=SCREEN_MAX_DECAY)
    ap.add_argument("--corr-threshold", type=float, default=SCREEN_CORR_THRESH)
    args = ap.parse_args()

    screen_factors({
        "min_abs_ic":     args.min_ic,
        "min_abs_icir":   args.min_icir,
        "max_decay_ratio": args.max_decay,
        "corr_threshold": args.corr_threshold,
    })
