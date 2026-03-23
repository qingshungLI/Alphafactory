#!/usr/bin/env python3
"""
AlphaFactory — 主管线
======================
统一编排: 因子挖掘 → IC 评估 → 筛选 → 组合 → 验证 → Qlib 回测

每个步骤调用对应模块, 不重复实现任何逻辑.

用法:
    python scripts/pipeline.py --full                    # 全流程
    python scripts/pipeline.py --combine --validate --backtest  # 组合+验证+回测
    python scripts/pipeline.py --mine --channels c,d     # 仅挖掘 C/D 通道
"""
import argparse
import json
import os
import sys
import time
import logging
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory"))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from config.settings import (
    VALIDATED_DIR, BACKTEST_START, BACKTEST_END, BACKTEST_TOP_N,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("pipeline")


# ── sys.argv 隔离: 防止子模块的 argparse 读到 pipeline 的参数 ──
from contextlib import contextmanager

@contextmanager
def isolated_argv(fake_argv=None):
    """
    临时替换 sys.argv, 防止被调用模块的 argparse 读到 pipeline 的参数.
    用法: with isolated_argv(): gp_main()
    """
    saved = sys.argv
    sys.argv = fake_argv or [sys.argv[0]]
    try:
        yield
    finally:
        sys.argv = saved


def banner(text: str):
    print(f"\n{'='*70}\n  {text}\n{'='*70}\n")


# ── Stage 1: 因子挖掘 ──
def stage_mine(channels: str = "a,b,c,d", rdagent_mode: str = "template",
               max_iter: int = 10):
    banner("Stage 1: 多通道因子挖掘")
    ch_list = [c.strip().lower() for c in channels.split(",")]
    results = {}

    if "a" in ch_list:
        logger.info("── Channel A: QuantaAlpha ──")
        try:
            from mining.channel_a_quantaalpha import extract_from_log
            log_path = str(PROJECT_ROOT / "log_quantaalpha.log")
            if os.path.exists(log_path):
                exprs = extract_from_log(log_path)
                results["a"] = {"extracted": len(exprs)}
            else:
                results["a"] = {"skipped": "no log file"}
        except Exception as e:
            results["a"] = {"error": str(e)}

    if "b" in ch_list:
        logger.info("── Channel B: AlphaGen RL ──")
        try:
            from mining.channel_b_alphagen import do_extract
            with isolated_argv():
                do_extract()
            results["b"] = {"status": "done"}
        except Exception as e:
            results["b"] = {"error": str(e)}

    if "c" in ch_list:
        logger.info("── Channel C: GP 遗传规划 ──")
        try:
            from mining.channel_c_gp import main as gp_main
            with isolated_argv():
                gp_main()
            results["c"] = {"status": "done"}
        except Exception as e:
            results["c"] = {"error": str(e)}

    if "d" in ch_list:
        logger.info("── Channel D: RD-Agent ──")
        try:
            if rdagent_mode == "template":
                from mining.channel_d_rdagent import run_template_mode
                run_template_mode(max_iter=max_iter)
            else:
                from mining.channel_d_rdagent import run_llm_mode
                run_llm_mode(max_iter=max_iter)
            results["d"] = {"status": "done"}
        except Exception as e:
            results["d"] = {"error": str(e)}

    return results


# ── Stage 2: IC 评估 ──
def stage_evaluate():
    banner("Stage 2: 全因子池 IC 评估")
    try:
        from evaluation.ic_evaluator import batch_evaluate
        with isolated_argv():
            df = batch_evaluate()
        return {"evaluated": len(df) if df is not None else 0}
    except Exception as e:
        return {"error": str(e)}


# ── Stage 3: 筛选 ──
def stage_screen():
    banner("Stage 3: 因子筛选")
    try:
        from factor_screening import screen_factors
        with isolated_argv():
            return screen_factors()
    except Exception as e:
        return {"error": str(e)}


# ── Stage 4: AlphaForge 动态组合 ──
def stage_combine(start: str, end: str, top_k: int = 15,
                  opt_method: str = "bayesian"):
    banner("Stage 4: AlphaForge 动态因子组合")
    from combination.combine_factors import run_combination_pipeline
    mega, report = run_combination_pipeline(
        start_date=start, end_date=end,
        top_k=top_k, opt_method=opt_method,
    )
    return report


# ── Stage 5: 验证 ──
def stage_validate(start: str, end: str):
    banner("Stage 5: DSR + CPCV 验证")
    from validation.validate_factors import validate_mega_alpha
    return validate_mega_alpha(start_time=start, end_time=end)


# ── Stage 6: Qlib 原生回测 ──
def stage_backtest(topk: int = 50, start: str = None, end: str = None):
    banner("Stage 6: Qlib 原生回测")
    try:
        from backtest.qlib_backtest import init_qlib, mega_alpha_to_pred, run_qlib_backtest, save_results
        init_qlib()
        pred = mega_alpha_to_pred()
        result = run_qlib_backtest(pred, topk=topk, start_time=start, end_time=end)
        save_results(result, tag="mega_alpha")
        return result.get("metrics", {})
    except Exception as e:
        logger.error(f"回测失败: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


# ── 完整 Pipeline ──
def run_full_pipeline(args):
    t0 = time.time()
    report = {"timestamp": datetime.now().isoformat(), "stages": {}}

    banner("AlphaFactory — 完整 Pipeline")

    if args.mine:
        report["stages"]["mine"] = stage_mine(
            channels=args.channels, rdagent_mode=args.rdagent_mode,
            max_iter=args.max_iter)

    if args.evaluate:
        report["stages"]["evaluate"] = stage_evaluate()

    if args.screen:
        report["stages"]["screen"] = stage_screen()

    if args.combine:
        report["stages"]["combine"] = stage_combine(
            start=args.start, end=args.end,
            top_k=args.top_k, opt_method=args.opt_method)

    if args.validate:
        report["stages"]["validate"] = stage_validate(
            start=args.start, end=args.end)

    if args.backtest:
        report["stages"]["backtest"] = stage_backtest(
            topk=args.topk_bt, start=args.start, end=args.end)

    elapsed = time.time() - t0
    report["total_time_sec"] = round(elapsed, 1)

    # 保存总报告
    VALIDATED_DIR.mkdir(parents=True, exist_ok=True)
    with open(VALIDATED_DIR / "pipeline_report.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n{'='*70}")
    print(f"Pipeline 完成 ({elapsed:.0f}s)")
    print(f"报告: {VALIDATED_DIR / 'pipeline_report.json'}")
    print(f"{'='*70}")

    return report


def main():
    ap = argparse.ArgumentParser(description="AlphaFactory 主管线")
    ap.add_argument("--full", action="store_true", help="全流程")
    ap.add_argument("--mine", action="store_true", help="因子挖掘")
    ap.add_argument("--evaluate", action="store_true", help="IC 评估")
    ap.add_argument("--screen", action="store_true", help="因子筛选")
    ap.add_argument("--combine", action="store_true", help="AlphaForge 组合")
    ap.add_argument("--validate", action="store_true", help="DSR+CPCV 验证")
    ap.add_argument("--backtest", action="store_true", help="Qlib 回测")

    ap.add_argument("--channels", default=None, help="挖掘通道, 例如 a,b,c,d")
    ap.add_argument("--rdagent-mode", default="template", choices=["template", "llm"])
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--start", default=BACKTEST_START)
    ap.add_argument("--end", default=BACKTEST_END)
    ap.add_argument("--top-k", type=int, default=15, help="组合 top-K 因子")
    ap.add_argument("--opt-method", default="bayesian", choices=["bayesian", "grid"])
    ap.add_argument("--topk-bt", type=int, default=BACKTEST_TOP_N, help="回测持仓数")

    args = ap.parse_args()

    if args.full:
        # --full 时若用户未显式指定通道, 默认执行全部 A/B/C/D.
        if args.channels is None:
            args.channels = "b"
        args.mine = args.evaluate = args.screen = True
        args.combine = args.validate = args.backtest = True

    # 非 --full 场景保持原有默认: 只跑 C/D.
    if args.channels is None:
        args.channels = "a,b,d"

    any_selected = any([args.mine, args.evaluate, args.screen,
                        args.combine, args.validate, args.backtest])
    if not any_selected:
        ap.print_help()
        return

    run_full_pipeline(args)


if __name__ == "__main__":
    main()
