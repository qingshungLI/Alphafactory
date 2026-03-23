#!/usr/bin/env python3
"""
AlphaFactory — Qlib 原生回测引擎
=================================
唯一的回测入口, 完全基于 Qlib 原生框架:
  - TopkDropoutStrategy
  - SimulatorExecutor
  - risk_analysis

不接受手动回测或 simple_backtest.

用法:
    python scripts/backtest/qlib_backtest.py
    python scripts/backtest/qlib_backtest.py --topk 30 --start 2020-01-01 --end 2025-06-30
    python scripts/backtest/qlib_backtest.py --mode model  # 内置 LightGBM 基线
"""
import argparse
import json
import logging
import os

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory"))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from config.settings import VALIDATED_DIR, QLIB_URI

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("qlib_backtest")


# =========================================================================
# 0. 绕过 Qlib 内置 benchmark 检查 (数据中无 SH000300 binary)
#    改为使用外部 bench_nav_sh000300.csv 计算基准收益
# =========================================================================
def _patch_benchmark_loading():
    """
    Monkey-patch PortfolioMetrics.init_bench:
    当 qlib 找不到 benchmark 数据时, 不抛异常, 而是设为空 Series.
    实际基准收益由 run_qlib_backtest() 中的外部 CSV 叠加逻辑处理.
    """
    try:
        import qlib.backtest.report as _report
        _orig_init_bench = _report.PortfolioMetrics.init_bench

        def _safe_init_bench(self, freq, benchmark_config):
            try:
                _orig_init_bench(self, freq, benchmark_config)
            except (ValueError, KeyError):
                logger.debug("Qlib 内置 benchmark 不可用, 跳过 (将使用外部基准)")
                self.bench = pd.Series(dtype=float)

        _report.PortfolioMetrics.init_bench = _safe_init_bench
        logger.info("已 patch PortfolioMetrics.init_bench (跳过内置 benchmark)")
    except Exception as e:
        logger.warning(f"Patch benchmark 失败: {e}")


# =========================================================================
# 1. 加载配置
# =========================================================================
def load_config() -> dict:
    config_path = PROJECT_ROOT / "config" / "qlib_config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


# =========================================================================
# 2. 初始化 Qlib
# =========================================================================
def init_qlib():
    import qlib
    from qlib.config import REG_CN
    qlib.init(provider_uri=str(QLIB_URI), region=REG_CN)
    logger.info(f"Qlib 初始化完成: {QLIB_URI}")
    _patch_benchmark_loading()  # 绕过 benchmark binary 缺失问题
def pick_dummy_benchmark() -> Optional[str]:
    """从 instruments('all') 中挑一只股票作为伪基准."""
    try:
        from qlib.data import D
        insts = D.instruments("all")
        inst_list = D.list_instruments(insts, as_list=True)
        if inst_list:
            bm = inst_list[0]
            logger.info(f"使用伪基准: {bm}")
            return bm
    except Exception as e:
        logger.warning(f"选择伪基准失败: {e}")
    return None

# =========================================================================
# 3. Mega-Alpha → Qlib pred 格式
# =========================================================================
def mega_alpha_to_pred(mega_df: pd.DataFrame = None,
                       pred_path: str = None) -> pd.Series:
    """
    将 Mega-Alpha 转为 Qlib 需要的 MultiIndex Series.
    优先从 pred.pkl 加载, 否则从 mega_alpha.parquet 转换.
    """
    if pred_path and Path(pred_path).exists():
        pred = pd.read_pickle(pred_path)
        if isinstance(pred, pd.Series):
            return pred
        return pred["score"] if "score" in pred.columns else pred.iloc[:, 0]

    if mega_df is None:
        pq = VALIDATED_DIR / "mega_alpha.parquet"
        if not pq.exists():
            raise FileNotFoundError(f"未找到 Mega-Alpha: {pq}")
        mega_df = pd.read_parquet(pq)

    stacked = mega_df.stack()
    stacked.index.names = ["datetime", "instrument"]
    stacked.name = "score"
    # 截面 rank 标准化
    stacked = stacked.groupby(level="datetime").rank(pct=True)
    return stacked.sort_index()


# =========================================================================
# 4. Qlib 原生回测 (backtest_daily)
# =========================================================================
"""
def _detect_benchmark(preferred: str = "SH000300") -> Optional[str]:
    
    检测 Qlib 数据中是否存在基准指数.
    如果不存在, 尝试常见替代, 最后返回
    
    try:
        from qlib.data import D
        candidates = [preferred, "SH000905", "SH000001", "SH000016"]
        for bm in candidates:
            try:
                df = D.features([bm], fields=["$close"], start_time="2020-01-01", end_time="2020-01-10")
                if df is not None and len(df) > 0:
                    logger.info(f"基准指数: {bm}")
                    return bm
            except Exception:
                continue
    except Exception:
        pass
    logger.warning(f"未找到可用基准指数, 回测将不使用基准")
    return None
"""""




def run_qlib_backtest(
    pred: pd.Series,
    topk: int = 50,
    n_drop: int = 5,
    benchmark: str = "SH000300",  # 参数保留但不用
    start_time: str = None,
    end_time: str = None,
) -> Dict[str, Any]:
    from qlib.contrib.evaluate import backtest_daily, risk_analysis

    config = load_config()
    bt_config = config.get("backtest", {})
    exchange_kwargs = bt_config.get("exchange_kwargs", {})

    EXCHANGE = {
        "limit_threshold": exchange_kwargs.get("limit_threshold", 0.095),
        "deal_price": exchange_kwargs.get("deal_price", "close"),
        "open_cost": exchange_kwargs.get("open_cost", 0.0005),
        "close_cost": exchange_kwargs.get("close_cost", 0.0015),
        "min_cost": exchange_kwargs.get("min_cost", 5),
    }

    dt_idx = pred.index.get_level_values("datetime")
    if start_time is None:
        start_time = str(dt_idx.min().date())
    if end_time is None:
        end_time = str(dt_idx.max().date())

    strategy_config = {
        "class": "TopkDropoutStrategy",
        "module_path": "qlib.contrib.strategy.signal_strategy",
        "kwargs": {"signal": pred, "topk": topk, "n_drop": n_drop},
    }


        # 不使用 Qlib 内置 benchmark，回测后自己叠加 SH000300 基准
    logger.info(
        f"Qlib 回测: topk={topk}, n_drop={n_drop}, "
        f"benchmark=SH000300(external), {start_time}~{end_time}"
    )

    backtest_kwargs = dict(
        start_time=start_time,
        end_time=end_time,
        strategy=strategy_config,
        exchange_kwargs=EXCHANGE,
    )

    report_normal, positions_normal = backtest_daily(**backtest_kwargs)
        # === 叠加外部 SH000300 基准 ===
    try:
        bench_df = pd.read_csv(
            PROJECT_ROOT / "data" / "bench_nav_sh000300.csv"
        )
        bench_df["date"] = pd.to_datetime(bench_df["date"])
        bench_df = bench_df.set_index("date").sort_index()

        # Qlib 回测报告的索引是 datetime，把日期对齐
        rep = report_normal.copy()
        rep_index = pd.to_datetime(rep.index)
        rep["date"] = rep_index.normalize()
        rep = rep.set_index("date")

        # 对齐日期，只保留两边都有的
        merged = rep.join(bench_df["bench_nav"], how="inner")
        # 还原原来的索引
        merged = merged.set_index(rep_index[rep_index.isin(merged.index)], drop=False)
        merged.index.name = report_normal.index.name

        # 用「日收益」形式添加一列 bench（从 bench_nav 差分得到）
        merged["bench"] = merged["bench_nav"].pct_change().fillna(0.0)

        # 更新回测报告
        report_normal = merged.drop(columns=["bench_nav"])
    except Exception as e:
        logger.warning(f"叠加 SH000300 基准失败，将只使用策略收益: {e}")

    # 安全检查: 如果 bench 列全为 NaN (patch 后的空基准), 则删除
    if "bench" in report_normal.columns and report_normal["bench"].isna().all():
        report_normal = report_normal.drop(columns=["bench"])
        logger.info("bench 列全为 NaN, 已删除 (使用策略绝对收益)")

    # 风险分析（你可以选择忽略 bench 的结果）
    analysis = {}
    if "bench" in report_normal.columns:
        analysis["excess_return_without_cost"] = risk_analysis(
            report_normal["return"] - report_normal["bench"], freq="day"
        )
        analysis["excess_return_with_cost"] = risk_analysis(
            report_normal["return"] - report_normal["bench"] - report_normal["cost"],
            freq="day",
        )
    else:
        analysis["return_without_cost"] = risk_analysis(
            report_normal["return"], freq="day"
        )
        analysis["return_with_cost"] = risk_analysis(
            report_normal["return"] - report_normal["cost"], freq="day"
        )

    metrics = _extract_metrics(analysis, report_normal)

    logger.info("=== Qlib 回测结果 ===")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v}")

    return {
        "metrics": metrics,
        "report_df": report_normal,
        "positions": positions_normal,
        "analysis": analysis,
    }

def _extract_metrics(analysis: dict, report_df: pd.DataFrame) -> dict:
    metrics = {}
    for label, result in analysis.items():
        if isinstance(result, (pd.DataFrame, pd.Series)):
            rd = result.to_dict() if isinstance(result, pd.Series) else (
                result.iloc[:, 0].to_dict() if len(result.columns) > 0 else {})
            for k, v in rd.items():
                if isinstance(v, (int, float, np.floating)):
                    metrics[f"{label}/{k}"] = round(float(v), 6)

    if "return" in report_df.columns:
        cumret = (1 + report_df["return"]).cumprod()
        metrics["total_return"] = round(float(cumret.iloc[-1] - 1), 4)
    if "bench" in report_df.columns:
        cumret_bench = (1 + report_df["bench"]).cumprod()
        metrics["bench_return"] = round(float(cumret_bench.iloc[-1] - 1), 4)
        metrics["excess_total_return"] = round(
            metrics.get("total_return", 0) - metrics["bench_return"], 4)
    return metrics


# =========================================================================
# 5. 内置模型基线 (Alpha158 + LightGBM)
# =========================================================================
def run_model_backtest(
    topk: int = 50,
    n_drop: int = 5,
    benchmark: str = "SH000300",
    start_train: str = "2016-01-01",
    end_train: str = "2022-12-31",
    start_valid: str = "2023-01-01",
    end_valid: str = "2023-12-31",
    start_test: str = "2024-01-01",
    end_test: str = "2025-06-30",
) -> Dict[str, Any]:
    """Alpha158 + LightGBM 端到端基线回测."""
    from qlib.contrib.data.handler import Alpha158
    from qlib.data.dataset import DatasetH
    from qlib.contrib.model.gbdt import LGBModel

    handler = Alpha158(
        start_time=start_train, end_time=end_test, instruments="all")
    dataset = DatasetH(
        handler=handler,
        segments={
            "train": (start_train, end_train),
            "valid": (start_valid, end_valid),
            "test": (start_test, end_test),
        },
    )

    model = LGBModel(
        loss="mse", colsample_bytree=0.8879, learning_rate=0.0421,
        subsample=0.8789, lambda_l1=205.6999, lambda_l2=580.9768,
        max_depth=8, num_leaves=210, num_threads=20,
    )
    logger.info(f"训练 LightGBM: {start_train}~{end_train}")
    model.fit(dataset)

    pred = model.predict(dataset, segment="test")
    pred_df = pred.to_frame("score")
    logger.info(f"预测: shape={pred_df.shape}")

    return run_qlib_backtest(
        pred=pred_df["score"],
        topk=topk, n_drop=n_drop, benchmark=benchmark,
        start_time=start_test, end_time=end_test,
    )


# =========================================================================
# 6. 保存结果
# =========================================================================
def save_results(results: dict, tag: str = ""):
    VALIDATED_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""

    if "metrics" in results:
        with open(VALIDATED_DIR / f"backtest_metrics{suffix}.json", "w") as f:
            json.dump(results["metrics"], f, indent=2, ensure_ascii=False)

    if "report_df" in results:
        results["report_df"].to_parquet(VALIDATED_DIR / f"backtest_report{suffix}.parquet")

    logger.info(f"结果已保存: {VALIDATED_DIR}")


# =========================================================================
# 7. 记录到 MLflow (可选)
# =========================================================================
def log_to_mlflow(metrics: dict, run_name: str = "backtest"):
    try:
        import mlflow
        mlflow.set_tracking_uri(f"file://{PROJECT_ROOT}/logs/mlflow")
        mlflow.set_experiment("alphafactory_backtest")
        with mlflow.start_run(run_name=run_name):
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k.replace("/", "_"), v)
            mlflow.log_param("run_time", datetime.now().isoformat())
        logger.info("MLflow 记录完成")
    except Exception as e:
        logger.debug(f"MLflow 跳过: {e}")


# =========================================================================
# CLI
# =========================================================================
def main():
    ap = argparse.ArgumentParser(description="AlphaFactory Qlib 原生回测")
    ap.add_argument("--mode", choices=["mega_alpha", "model"], default="mega_alpha",
                    help="mega_alpha=自研因子回测, model=内置基线模型")
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--n-drop", type=int, default=5)
    ap.add_argument("--start", type=str, default="2020-01-01")
    ap.add_argument("--end", type=str, default="2025-06-30")
    ap.add_argument("--benchmark", type=str, default="SH000300")
    args = ap.parse_args()

    init_qlib()

    if args.mode == "mega_alpha":
        pred = mega_alpha_to_pred()
        result = run_qlib_backtest(
            pred, topk=args.topk, n_drop=args.n_drop,
            benchmark=args.benchmark,
            start_time=args.start, end_time=args.end,
        )
    else:
        result = run_model_backtest(
            topk=args.topk, n_drop=args.n_drop, benchmark=args.benchmark)

    save_results(result, tag=args.mode)
    log_to_mlflow(result["metrics"], run_name=f"{args.mode}_{datetime.now():%Y%m%d}")

    print(f"\n=== 回测完成 ===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()