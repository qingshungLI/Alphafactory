#!/usr/bin/env python3
"""
AlphaFactory — Channel A: QuantaAlpha 因子挖掘
================================================
子命令:
    extract  — 从 log 文件提取已产出的因子表达式并注册
    run      — 启动 QuantaAlpha 挖掘 (自动检测入口)

用法:
    python scripts/mining/channel_a_quantaalpha.py extract --log /dev/shm/alphafactory/log_quantaalpha.log
    python scripts/mining/channel_a_quantaalpha.py run --n-factors 20
"""
import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

QUANTAALPHA_DIR = os.path.join(PROJECT_ROOT, "repos", "QuantaAlpha")
CHANNEL_A_DIR = os.path.join(PROJECT_ROOT, "factors", "channel_a")
FACTOR_EXPR_PAT = re.compile(r'factor_expression:\s*(.+?)\s*$')


def extract_from_log(log_path: str, dry_run: bool = False) -> list:
    """从 QuantaAlpha 日志中提取因子表达式."""
    log_path = Path(log_path)
    if not log_path.exists():
        print(f"日志不存在: {log_path}")
        return []

    raw = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = FACTOR_EXPR_PAT.search(line)
        if not m:
            continue
        expr = re.sub(r'\s+', ' ', m.group(1).strip())
        if expr and '$' in expr:
            raw.append(expr)

    seen, uniq = set(), []
    for e in raw:
        if e not in seen:
            seen.add(e)
            uniq.append(e)

    os.makedirs(CHANNEL_A_DIR, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    txt_path = os.path.join(CHANNEL_A_DIR, f"quantaalpha_expr_{ts}.txt")
    Path(txt_path).write_text('\n'.join(uniq) + ('\n' if uniq else ''), encoding='utf-8')
    print(f"提取 {len(uniq)} 个表达式 → {txt_path}")

    if dry_run:
        return uniq

    from factor_pool import register_factor
    for i, expr in enumerate(uniq, 1):
        register_factor(
            expression=expr, channel="channel_a",
            metadata={'source': 'quantaalpha_log', 'expr_rank': i},
            overwrite=False,
        )
    print(f"已注册 {len(uniq)} 个因子到 channel_a")
    return uniq


def _find_entry_script(repo_dir: str) -> str:
    """
    智能检测 QuantaAlpha 入口脚本.
    策略: 搜索 repo 目录下所有 .py 文件, 找包含 if __name__ 的主脚本.
    """
    # 1. 常见入口名
    common_names = [
        "run.py", "main.py", "train.py", "generate.py",
        "mine.py", "alpha_mine.py", "factor_mine.py",
        "quantaalpha/run.py", "quantaalpha/main.py",
        "src/run.py", "src/main.py",
    ]
    for name in common_names:
        p = os.path.join(repo_dir, name)
        if os.path.exists(p):
            return p

    # 2. 扫描根目录 .py 文件, 找有 argparse 或 if __name__ 的
    candidates = []
    for f in sorted(os.listdir(repo_dir)):
        if not f.endswith('.py'):
            continue
        fp = os.path.join(repo_dir, f)
        try:
            content = open(fp, 'r', encoding='utf-8', errors='ignore').read(5000)
            if 'if __name__' in content:
                # 优先级: 有 argparse > 有 main() > 其他
                score = 0
                if 'argparse' in content:
                    score += 2
                if 'def main' in content:
                    score += 1
                candidates.append((score, fp))
        except Exception:
            pass

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    # 3. 检查 setup.py 的 console_scripts
    setup_py = os.path.join(repo_dir, "setup.py")
    if os.path.exists(setup_py):
        content = open(setup_py, 'r', errors='ignore').read()
        m = re.search(r'console_scripts.*?[\'"](\S+?)=(\S+?):(\S+?)[\'"]', content)
        if m:
            module_path = m.group(2).replace('.', '/') + '.py'
            entry = os.path.join(repo_dir, module_path)
            if os.path.exists(entry):
                return entry

    return None


def run_quantaalpha(n_factors: int = 40, extra_args: str = "") -> int:
    """启动 QuantaAlpha 挖掘.

    当前实现：直接调用 QuantaAlpha 仓库根目录下的 run.sh，
    把研究方向作为自然语言 prompt 传入。
    """
    if not os.path.isdir(QUANTAALPHA_DIR):
        print(f"ERROR: QuantaAlpha 目录不存在: {QUANTAALPHA_DIR}")
        print("请先 git clone QuantaAlpha 到该目录:")
        print(f"  cd {os.path.join(PROJECT_ROOT, 'repos')}")
        print("  git clone https://github.com/QuantaAlpha/QuantaAlpha.git QuantaAlpha")
        return 1

    # 研究方向：可以根据 n_factors 拼一个描述，也可以后面改成参数
    research_topic = f"CSI300 价量因子挖掘，目标挖掘约 {n_factors} 个有效因子"

    log_path = os.path.join(PROJECT_ROOT, "log_quantaalpha.log")
    # 注意用双引号包裹研究方向，避免空格打断命令
    cmd = (
        f'cd {QUANTAALPHA_DIR} && '
        f'./run.sh "{research_topic}" {extra_args} 2>&1 | tee {log_path}'
    )

    print(f"启动 QuantaAlpha: {cmd}")
    ret = subprocess.call(cmd, shell=True)

    if ret == 0 and os.path.exists(log_path):
        print("\n挖掘完成, 自动提取因子...")
        extract_from_log(log_path)
    else:
        print(f"\nQuantaAlpha 运行失败, 返回码: {ret}")
    return ret


def main():
    ap = argparse.ArgumentParser(description="Channel A: QuantaAlpha")
    sub = ap.add_subparsers(dest="command")

    p_ext = sub.add_parser("extract", help="从日志提取因子")
    p_ext.add_argument("--log", default=os.path.join(PROJECT_ROOT, "log_quantaalpha.log"))
    p_ext.add_argument("--dry-run", action="store_true")

    p_run = sub.add_parser("run", help="启动挖掘")
    p_run.add_argument("--n-factors", type=int, default=40)
    p_run.add_argument("--extra-args", default="")

    args = ap.parse_args()
    if args.command == "extract":
        extract_from_log(args.log, dry_run=args.dry_run)
    elif args.command == "run":
        run_quantaalpha(args.n_factors, args.extra_args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
