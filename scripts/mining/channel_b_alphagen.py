#!/usr/bin/env python3
"""
AlphaFactory — Channel B: AlphaGen RL 因子提取 & 导入
======================================================
子命令:
    extract  — 提取 + 去重 + 注册
    export   — 导出 top-N 因子
    run      — 启动 AlphaGen 训练 (自动检测入口)

用法:
    python scripts/mining/channel_b_alphagen.py extract
    python scripts/mining/channel_b_alphagen.py run --seeds 0,42,123
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

ALPHAGEN_DIR = os.path.join(PROJECT_ROOT, "alphagen_rl")
RESULTS_DIR = os.path.join(ALPHAGEN_DIR, "out", "results")
CHANNEL_B_DIR = os.path.join(PROJECT_ROOT, "factors", "channel_b")


# ── 1. 扫描 pool.json ──
def find_final_pools(results_dir: str = None) -> List[dict]:
    results_dir = results_dir or RESULTS_DIR
    if not os.path.isdir(results_dir):
        # 尝试其他常见目录
        alt_dirs = [
            os.path.join(ALPHAGEN_DIR, "results"),
            os.path.join(ALPHAGEN_DIR, "output"),
            os.path.join(ALPHAGEN_DIR, "out"),
        ]
        for d in alt_dirs:
            if os.path.isdir(d):
                results_dir = d
                break
        else:
            return []

    # 递归搜索所有 pool.json
    pool_files = glob.glob(os.path.join(results_dir, "**", "*pool*.json"), recursive=True)
    if not pool_files:
        return []

    # 按目录分组, 每组取 step 最大的
    dir_pools = defaultdict(list)
    for pf in pool_files:
        dir_pools[os.path.dirname(pf)].append(pf)

    pools = []
    for dirname, files in dir_pools.items():
        def _step(p):
            nums = re.findall(r'(\d+)', os.path.basename(p))
            return int(nums[0]) if nums else 0

        files.sort(key=_step)
        best = files[-1]
        try:
            with open(best) as f:
                data = json.load(f)
        except Exception:
            continue

        # 推断 seed
        seed_match = re.search(r'seed[_-]?(\d+)', dirname)
        seed = int(seed_match.group(1)) if seed_match else -1
        pools.append({
            "seed_dir": os.path.basename(dirname), "seed": seed,
            "steps": _step(best), "path": best, "data": data,
        })
        n_exprs = len(data.get("exprs", data.get("expressions", [])))
        print(f"  Seed {seed:>3d}: {_step(best)} steps, {n_exprs} factors")

    return pools


# ── 2. 跨 seed 去重 ──
def _normalize_expr(expr: str) -> str:
    return re.sub(r'\s+', '', expr)


def extract_unique_factors(pools: List[dict]) -> List[dict]:
    seen: Dict[str, dict] = {}
    for pool in pools:
        exprs = pool["data"].get("exprs", pool["data"].get("expressions", []))
        weights = pool["data"].get("weights", [1.0] * len(exprs))
        seed = pool["seed"]
        for expr, w in zip(exprs, weights):
            norm = _normalize_expr(expr)
            h = hashlib.md5(norm.encode()).hexdigest()[:12]
            rec = {"expression": expr, "hash": h, "weight": w,
                   "abs_weight": abs(w), "seed": seed, "steps": pool["steps"]}
            if h not in seen or abs(w) > seen[h]["abs_weight"]:
                seen[h] = rec
    return sorted(seen.values(), key=lambda x: x["abs_weight"], reverse=True)


# ── 3. 注册到因子池 ──
def register_to_pool(factors: List[dict], top_k: int = None):
    from factor_pool import register_factor, print_pool_summary
    if top_k:
        factors = factors[:top_k]
    for f in factors:
        register_factor(
            expression=f["expression"], channel="channel_b",
            metadata={"abs_weight": round(f["abs_weight"], 6),
                      "seed": f["seed"], "source": "alphagen_rl"},
        )
    print(f"\n注册完成: {len(factors)} 个因子 → channel_b")
    print_pool_summary()


# ── 4. extract 主流程 ──
def do_extract(top_k: int = None):
    print("=" * 60)
    print("AlphaGen RL 因子提取")
    print("=" * 60)

    pools = find_final_pools()
    if not pools:
        print("ERROR: 未找到 pool.json")
        print(f"  搜索路径: {RESULTS_DIR}")
        print("  请确认 AlphaGen 训练已完成且结果在正确位置")
        return

    factors = extract_unique_factors(pools)
    total_raw = sum(len(p["data"].get("exprs", p["data"].get("expressions", []))) for p in pools)
    print(f"\n  原始: {total_raw} | 去重后: {len(factors)}")

    for i, f in enumerate(factors[:20]):
        expr_short = f["expression"][:55] + "..." if len(f["expression"]) > 55 else f["expression"]
        print(f"  {i+1:>3d} | w={f['abs_weight']:>8.4f} | {expr_short}")

    register_to_pool(factors, top_k)


# ── 5. 启动 AlphaGen 训练 ──
def _find_entry_script(repo_dir: str) -> str:
    """智能检测 AlphaGen 入口脚本."""
    # 常见入口名
    candidates = [
        "train_maskable_ppo.py", "train.py", "run.py", "main.py",
        "train_rl.py", "train_ppo.py",
        "alphagen/train.py", "alphagen/main.py",
        "scripts/train.py",
    ]
    for name in candidates:
        p = os.path.join(repo_dir, name)
        if os.path.exists(p):
            return p

    # 扫描所有 .py, 找 train 相关的
    for f in sorted(os.listdir(repo_dir)):
        if not f.endswith('.py'):
            continue
        if 'train' in f.lower():
            return os.path.join(repo_dir, f)

    # 扫描有 if __name__ 的
    for f in sorted(os.listdir(repo_dir)):
        if not f.endswith('.py'):
            continue
        fp = os.path.join(repo_dir, f)
        try:
            content = open(fp, 'r', errors='ignore').read(3000)
            if 'if __name__' in content and ('train' in content.lower() or 'ppo' in content.lower()):
                return fp
        except Exception:
            pass

    return None


def run_alphagen(seeds: str = "0,42,123", steps: int = 100000, pool_capacity: int = 20):
    """启动 AlphaGen RL 训练.

    当前实现：直接在 alphagen_rl 根目录下调用
        python -m scripts.rl ...
    不再依赖自动检测某个 train.py 入口。
    """
    if not os.path.isdir(ALPHAGEN_DIR):
        print(f"ERROR: AlphaGen 目录不存在: {ALPHAGEN_DIR}")
        print("请先获取 AlphaGen 源码:")
        print(f"  cd {PROJECT_ROOT}")
        print("  git clone https://github.com/RL-MLDM/alphagen.git alphagen_rl")
        return 1

    # 保留入口探测，只作为诊断信息
    entry = _find_entry_script(ALPHAGEN_DIR)
    if entry is not None:
        print(f"检测到可能的入口脚本: {os.path.basename(entry)}")
    else:
        print("未检测到特定入口脚本，使用 python -m scripts.rl 启动")

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip() != ""]
    print(f"启动 AlphaGen, seeds={seed_list}")

    for seed in seed_list:
        cmd = (
            f"cd {ALPHAGEN_DIR} && "
            f"python -m scripts.rl "
            f"--random_seeds {seed} "
            f"--pool_capacity {pool_capacity} "
            f"--steps {steps}"
        )
        print(f"\n{'='*50}\n  Seed {seed}: {cmd}\n{'='*50}")
        ret = subprocess.call(cmd, shell=True)
        if ret != 0:
            print(f"  Seed {seed} 失败 (return={ret})")

    print("\n训练完成, 自动提取因子...")
    do_extract()


def main():
    ap = argparse.ArgumentParser(description="Channel B: AlphaGen RL")
    sub = ap.add_subparsers(dest="command")

    p_ext = sub.add_parser("extract")
    p_ext.add_argument("--top-k", type=int, default=None)

    p_run = sub.add_parser("run")
    p_run.add_argument("--seeds", default="0,42,123")
    p_run.add_argument("--steps", type=int, default=100000)
    p_run.add_argument("--pool-capacity", type=int, default=20)

    args = ap.parse_args()
    if args.command == "extract":
        do_extract(args.top_k)
    elif args.command == "run":
        run_alphagen(args.seeds, args.steps, args.pool_capacity)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
