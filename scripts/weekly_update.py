#!/usr/bin/env python3
"""
AlphaFactory - 周更新编排脚本
================================
每周运行一次, 完成: 数据增量更新 → HDF5 重建 → 因子挖掘 → 验证入库

完整流程:
  Step 1: Ricequant 增量拉取 (只拉最近 10 天)
  Step 2: Qlib binary 增量追加 (dump_update)
  Step 3: 重建 QuantaAlpha daily_pv.h5 (从 Qlib 生成, ~10s)
  Step 4: GP 因子挖掘 (Channel C)
  Step 5: 验证管线 (DSR + CPCV)
  Step 6: [可选] RD-Agent 迭代 (Channel A)

用法:
    # 完整周更新
    python scripts/weekly_update.py

    # 只更新数据, 不挖因子
    python scripts/weekly_update.py --data-only

    # 跳过数据更新, 只跑挖掘+验证
    python scripts/weekly_update.py --skip-data

    # 设置 crontab 每周日 2:00AM 运行
    # 0 2 * * 0 cd /dev/shm/alphafactory && /dev/shm/miniconda3/envs/alphafactory/bin/python scripts/weekly_update.py >> logs/weekly.log 2>&1
"""
import os
import sys
import json
import time
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(
                os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory"),
                "logs", f"weekly_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            ),
            encoding="utf-8",
        ),
    ],
)
logger = logging.getLogger("weekly_update")

PROJECT_ROOT = os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory")
sys.path.insert(0, str(PROJECT_ROOT) if hasattr(PROJECT_ROOT, "name") else PROJECT_ROOT)


def step1_fetch_data():
    """Step 1: Ricequant 增量拉取"""
    logger.info("=" * 60)
    logger.info("Step 1: Ricequant 增量数据拉取")
    logger.info("=" * 60)

    from scripts.data_pipeline.rq_fetcher import incremental_fetch
    result = incremental_fetch(lookback_days=10)
    logger.info(f"增量数据: {result['start_date']} ~ {result['end_date']}")
    return result


def step2_update_qlib(fetch_result):
    """Step 2: 增量更新 Qlib binary"""
    logger.info("=" * 60)
    logger.info("Step 2: 增量更新 Qlib binary")
    logger.info("=" * 60)

    from scripts.data_pipeline.convert_to_qlib import incremental_update
    qlib_dir = incremental_update(
        bars_path=fetch_result["bars_path"],
        adj_path=fetch_result["adj_path"],
    )
    logger.info(f"Qlib binary 更新完成: {qlib_dir}")
    return qlib_dir


def step3_rebuild_hdf5():
    """Step 3: 重建 QuantaAlpha HDF5 (从 Qlib 数据一次性生成)"""
    logger.info("=" * 60)
    logger.info("Step 3: 重建 QuantaAlpha HDF5")
    logger.info("=" * 60)

    from scripts.data_pipeline.generate_hdf5 import generate_daily_pv_h5, generate_debug_h5
    h5_path = generate_daily_pv_h5()
    debug_path = generate_debug_h5()
    logger.info(f"HDF5 full: {h5_path}")
    logger.info(f"HDF5 debug: {debug_path}")
    return h5_path


def step4_mine_factors():
    """Step 4: GP 因子挖掘"""
    logger.info("=" * 60)
    logger.info("Step 4: GP 因子挖掘 (Channel C)")
    logger.info("=" * 60)

    from scripts.mining.channel_c_gp import GPMiner

    miner = GPMiner(
        pop_size=200,
        n_generations=20,
        hof_size=10,
    )
    result = miner.run()
    logger.info(f"GP 挖掘完成: {len(result.get('pareto_factors', []))} 个 Pareto 因子")
    return result


def step5_validate():
    """Step 5: 验证管线"""
    logger.info("=" * 60)
    logger.info("Step 5: 验证管线 (DSR + CPCV)")
    logger.info("=" * 60)

    from scripts.validation.pipeline import run_validation_pipeline
    validated = run_validation_pipeline(dsr_threshold=0.3)
    logger.info(f"验证完成: {len(validated)} 个因子通过")
    return validated


def step6_rdagent():
    """Step 6: RD-Agent 迭代 (可选)"""
    logger.info("=" * 60)
    logger.info("Step 6: RD-Agent 迭代")
    logger.info("=" * 60)

    try:
        from scripts.rdagent_runner import create_runner
        runner = create_runner(mode="auto")
        result = runner.run(n_loops=3)
        logger.info(f"RD-Agent 完成: {result}")
        return result
    except Exception as e:
        logger.warning(f"RD-Agent 不可用, 跳过: {e}")
        return None


def run_weekly_update(
    data_only: bool = False,
    skip_data: bool = False,
    skip_rdagent: bool = False,
):
    """
    周更新主入口

    Parameters
    ----------
    data_only : bool
        只更新数据, 不挖因子
    skip_data : bool
        跳过数据更新, 只跑挖掘+验证
    skip_rdagent : bool
        跳过 RD-Agent 迭代
    """
    os.makedirs(os.path.join(PROJECT_ROOT, "logs"), exist_ok=True)

    t0 = time.time()
    report = {
        "timestamp": datetime.now().isoformat(),
        "steps": {},
    }

    try:
        # ===== 数据更新 =====
        if not skip_data:
            try:
                t1 = time.time()
                fetch_result = step1_fetch_data()
                report["steps"]["fetch"] = {
                    "status": "ok",
                    "elapsed": time.time() - t1,
                    "date_range": f"{fetch_result['start_date']}~{fetch_result['end_date']}",
                }

                t1 = time.time()
                step2_update_qlib(fetch_result)
                report["steps"]["qlib_update"] = {
                    "status": "ok", "elapsed": time.time() - t1,
                }

                t1 = time.time()
                step3_rebuild_hdf5()
                report["steps"]["hdf5"] = {
                    "status": "ok", "elapsed": time.time() - t1,
                }
            except Exception as e:
                logger.error(f"数据更新失败: {e}", exc_info=True)
                report["steps"]["data"] = {"status": "error", "error": str(e)}
                if data_only:
                    return report
        else:
            logger.info("跳过数据更新 (--skip-data)")

        if data_only:
            logger.info("仅数据更新模式, 完成")
            return report

        # ===== 因子挖掘 =====
        try:
            t1 = time.time()
            mine_result = step4_mine_factors()
            report["steps"]["mining"] = {
                "status": "ok",
                "elapsed": time.time() - t1,
                "n_factors": len(mine_result.get("pareto_factors", [])),
            }
        except Exception as e:
            logger.error(f"因子挖掘失败: {e}", exc_info=True)
            report["steps"]["mining"] = {"status": "error", "error": str(e)}

        # ===== 验证 =====
        try:
            t1 = time.time()
            validated = step5_validate()
            report["steps"]["validation"] = {
                "status": "ok",
                "elapsed": time.time() - t1,
                "n_validated": len(validated),
            }
        except Exception as e:
            logger.error(f"验证失败: {e}", exc_info=True)
            report["steps"]["validation"] = {"status": "error", "error": str(e)}

        # ===== RD-Agent =====
        if not skip_rdagent:
            try:
                t1 = time.time()
                step6_rdagent()
                report["steps"]["rdagent"] = {
                    "status": "ok", "elapsed": time.time() - t1,
                }
            except Exception as e:
                logger.warning(f"RD-Agent 跳过: {e}")
                report["steps"]["rdagent"] = {"status": "skipped", "error": str(e)}

    finally:
        report["total_elapsed"] = time.time() - t0
        # 保存报告
        report_path = os.path.join(
            PROJECT_ROOT, "logs",
            f"weekly_report_{datetime.now().strftime('%Y%m%d')}.json"
        )
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"周更新报告: {report_path}")

    total = time.time() - t0
    logger.info(f"\n{'='*60}")
    logger.info(f"周更新完成! 总耗时: {total/60:.1f} 分钟")
    logger.info(f"{'='*60}")

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AlphaFactory 周更新")
    parser.add_argument("--data-only", action="store_true",
                        help="只更新数据, 不挖因子")
    parser.add_argument("--skip-data", action="store_true",
                        help="跳过数据更新")
    parser.add_argument("--skip-rdagent", action="store_true",
                        help="跳过 RD-Agent")
    args = parser.parse_args()

    run_weekly_update(
        data_only=args.data_only,
        skip_data=args.skip_data,
        skip_rdagent=args.skip_rdagent,
    )
