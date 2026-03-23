#!/usr/bin/env python3
"""
AlphaFactory — 创新模块: 因子交互发现
=======================================
核心思想: 单因子 IC 不代表组合贡献, 某些因子对存在非线性协同效应.
本模块系统性地发现因子间的交互项 (interaction terms),
构造新的 "meta-factor" 并注册到因子池.

方法:
  1. Pairwise 交互扫描: 对 top-K 因子两两组合
  2. 交互类型: 乘积 (Mul), 比值 (Div), 差值 (Sub), 条件选择 (If)
  3. 增量 IC 测试: 交互因子的 IC 是否显著高于两个成分因子
  4. 通过者注册为 channel_e (交互通道)

用法:
    python scripts/mining/factor_interaction.py --top-k 20
    python scripts/mining/factor_interaction.py --top-k 10 --methods mul,div
"""
import argparse
import itertools
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict

PROJECT_ROOT = os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))


def get_top_factors(k: int = 20) -> List[dict]:
    """从因子池获取 top-k 活跃因子."""
    from factor_pool import _load_registry
    registry = _load_registry()
    active = [r for r in registry if r.get("status") == "active"
              and r.get("expression")]
    active.sort(key=lambda x: abs(x.get("test_ic", 0) or 0), reverse=True)
    return active[:k]


def generate_interactions(factors: List[dict],
                          methods: List[str] = None) -> List[dict]:
    """
    生成因子交互表达式.

    Parameters
    ----------
    factors : list of factor dicts
    methods : list of interaction types

    Returns
    -------
    list of {"expression": str, "parent_a": str, "parent_b": str, "method": str}
    """
    if methods is None:
        methods = ["mul", "div", "sub", "condrank"]

    interactions = []
    for (fa, fb) in itertools.combinations(factors, 2):
        ea, eb = fa["expression"], fb["expression"]
        ida, idb = fa["factor_id"], fb["factor_id"]

        for method in methods:
            if method == "mul":
                expr = f"Mul({ea},{eb})"
            elif method == "div":
                expr = f"Div({ea},Add(Abs({eb}),0.0001))"
            elif method == "sub":
                expr = f"Sub({ea},{eb})"
            elif method == "condrank":
                # 条件排名: 当 B > median 时取 A, 否则取 -A
                expr = f"Mul(Sign({eb}),{ea})"
            else:
                continue

            interactions.append({
                "expression": expr,
                "parent_a": ida,
                "parent_b": idb,
                "method": method,
            })

    return interactions


def evaluate_interaction(interaction: dict, evaluator, label: pd.DataFrame,
                         parent_ics: Dict[str, float]) -> dict:
    """
    评估交互因子, 判断是否有增量 IC.

    Returns
    -------
    dict with IC metrics + "incremental_ic" flag
    """
    from evaluation.ic_evaluator import evaluate_factor

    metrics = evaluate_factor(interaction["expression"], evaluator, label)
    if "error" in metrics:
        return metrics

    # 增量 IC: 交互因子 |test_IC| > max(parent_a IC, parent_b IC)
    parent_max = max(
        abs(parent_ics.get(interaction["parent_a"], 0)),
        abs(parent_ics.get(interaction["parent_b"], 0)),
    )
    interaction_ic = abs(metrics.get("test_ic", 0))
    metrics["incremental_ic"] = interaction_ic > parent_max * 1.05  # 至少 5% 提升
    metrics["ic_improvement"] = round(interaction_ic - parent_max, 6)
    metrics["parent_a"] = interaction["parent_a"]
    metrics["parent_b"] = interaction["parent_b"]
    metrics["method"] = interaction["method"]

    return metrics


def run_interaction_discovery(top_k: int = 20,
                               methods: str = "mul,div,sub,condrank",
                               min_improvement: float = 0.001):
    """主流程."""
    print("=" * 70)
    print("AlphaFactory — 因子交互发现 (Factor Interaction Discovery)")
    print("=" * 70)

    # 1. 获取 top 因子
    factors = get_top_factors(top_k)
    print(f"\nTop {len(factors)} 因子:")
    parent_ics = {}
    for f in factors:
        ic = f.get("test_ic", 0) or 0
        parent_ics[f["factor_id"]] = ic
        print(f"  {f['factor_id']}: IC={ic:.4f}")

    # 2. 生成交互
    method_list = [m.strip() for m in methods.split(",")]
    interactions = generate_interactions(factors, method_list)
    print(f"\n生成 {len(interactions)} 个交互因子 (methods={method_list})")

    # 3. 加载数据
        # 3. 加载数据
    from evaluation.ic_evaluator import load_all_fields
    from evaluation.expression_eval import ExpressionEvaluator

    fields, label = load_all_fields()
    evaluator = ExpressionEvaluator(fields)

    # 4. 评估
    results = []
    success, fail, improved = 0, 0, 0

    for i, inter in enumerate(interactions):
        short = inter["expression"][:60] + "..." if len(inter["expression"]) > 60 else inter["expression"]
        print(f"\n[{i+1}/{len(interactions)}] {inter['method']}: {short}")

        metrics = evaluate_interaction(inter, evaluator, label, parent_ics)
        if "error" in metrics:
            print(f"  ❌ {metrics['error']}")
            fail += 1
            continue

        success += 1
        ic = metrics.get("test_ic", 0)
        improvement = metrics.get("ic_improvement", 0)
        is_better = metrics.get("incremental_ic", False)

        print(f"  IC={ic:.4f}  improvement={improvement:+.4f}  {'✅ BETTER' if is_better else '➖ no gain'}")

        if is_better and abs(improvement) >= min_improvement:
            improved += 1
            metrics["ic_series"] = metrics.pop("ic_series", None)
            results.append({**inter, **metrics})

    # 5. 注册最佳交互因子
    print(f"\n{'='*70}")
    print(f"评估完成: {success} 成功, {fail} 失败, {improved} 有增量")

    if results:
        from factor_pool import register_factor

        results.sort(key=lambda x: abs(x.get("test_ic", 0)), reverse=True)
        print(f"\nTop 交互因子:")
        for r in results[:20]:
            short = r["expression"][:50] + "..." if len(r["expression"]) > 50 else r["expression"]
            print(f"  {r['method']:10s} IC={r['test_ic']:.4f} (+{r['ic_improvement']:.4f})  {short}")

            register_factor(
                expression=r["expression"],
                channel="channel_e",
                metadata={
                    "test_ic": r["test_ic"],
                    "icir": r.get("icir", 0),
                    "parent_a": r["parent_a"],
                    "parent_b": r["parent_b"],
                    "method": r["method"],
                    "ic_improvement": r["ic_improvement"],
                    "source": "factor_interaction",
                },
            )

        # 保存结果
        out_path = os.path.join(PROJECT_ROOT, "factor_interaction_results.json")
        save_results = [{k: v for k, v in r.items()
                         if k != "ic_series" and not isinstance(v, pd.Series)}
                        for r in results]
        with open(out_path, "w") as f:
            json.dump(save_results, f, indent=2, ensure_ascii=False)
        print(f"\n结果: {out_path}")

    return results


def main():
    ap = argparse.ArgumentParser(description="因子交互发现")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--methods", default="mul,div,sub,condrank")
    ap.add_argument("--min-improvement", type=float, default=0.001)
    args = ap.parse_args()

    run_interaction_discovery(
        top_k=args.top_k,
        methods=args.methods,
        min_improvement=args.min_improvement,
    )


if __name__ == "__main__":
    main()
