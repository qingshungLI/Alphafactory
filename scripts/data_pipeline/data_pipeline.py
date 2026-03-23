#!/usr/bin/env python3
"""
AlphaFactory 统一数据管道 (v2 — 兼容 Qlib 0.9.6)
===================================================
功能: Ricequant -> CSV -> Qlib 二进制 (完整转换, 一个脚本搞定)

修复记录 (相对原版):
  1. 目录名小写化: qlib 0.9.6 用 instrument.lower() 查找路径
  2. 添加 4 字节 float32 header: qlib 0.9.6 期望 bin 文件首 4 字节是 start_index
  3. SH000300 指数写入 binary: 使 qlib backtest benchmark 可用
  4. 生成 bench_nav_sh000300.csv: 供外部基准叠加
  5. 生成 csi300.txt instruments: 供 D.instruments("csi300") 使用
  6. 不再依赖外部 dump_bin.py: 全部用 Python 原生写入

用法:
  python data_pipeline.py --action full --start 2016-01-01 --end 2025-12-31
  python data_pipeline.py --action test          # 仅测试 Ricequant 连接
  python data_pipeline.py --action convert_only   # 跳过拉取, 仅从 raw/ 重新转换
"""
import os, sys, struct, logging
from datetime import datetime
from typing import List, Optional, Dict
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("data_pipeline")

# ============================================================================
# 配置
# ============================================================================
PROJECT_ROOT = os.environ.get('ALPHAFACTORY_ROOT', '/dev/shm/alphafactory')
RAW_DIR      = os.path.join(PROJECT_ROOT, "data", "raw")
CACHE_DIR    = os.path.join(PROJECT_ROOT, "data", "cache")
CSV_DIR      = os.path.join(CACHE_DIR, "per_stock_csv")
QLIB_DIR     = os.path.join(PROJECT_ROOT, "data", "qlib_binary")
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")

FIELDS = ["open", "close", "high", "low", "volume", "amount", "vwap", "factor"]

for d in [RAW_DIR, CACHE_DIR, CSV_DIR, QLIB_DIR]:
    os.makedirs(d, exist_ok=True)


# ============================================================================
# 第一步: Ricequant 数据拉取 (与原版完全一致)
# ============================================================================
def init_rqdatac() -> bool:
    """初始化 Ricequant 连接"""
    try:
        import rqdatac
        rqdatac.init()
        logger.info("✓ Ricequant 连接成功")
        return True
    except Exception as e:
        logger.error(f"✗ Ricequant 连接失败: {e}")
        return False


def get_index_components(index_code: str, date: Optional[str] = None) -> List[str]:
    """获取指数成分股"""
    import rqdatac
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")
    components = rqdatac.index_components(index_code, date=date)
    logger.info(f"  {index_code} @ {date}: {len(components)} 只成分股")
    return list(components)


def fetch_daily_bars(stock_list: List[str], start_date: str, end_date: str) -> pd.DataFrame:
    """拉取日频行情"""
    import rqdatac
    logger.info(f"拉取 {len(stock_list)} 只股票日频数据: {start_date} ~ {end_date}")
    df = rqdatac.get_price(
        order_book_ids=stock_list,
        start_date=start_date,
        end_date=end_date,
        frequency="1d",
        fields=["open", "high", "low", "close", "volume", "total_turnover", "num_trades"],
        adjust_type="none",
        expect_df=True,
    )
    logger.info(f"  拉取完成: {df.shape[0]} 行 x {df.shape[1]} 列")
    return df


def fetch_adjust_factor(stock_list: List[str], start_date: str, end_date: str) -> pd.DataFrame:
    """拉取复权因子"""
    import rqdatac
    logger.info(f"拉取 {len(stock_list)} 只股票复权因子")
    df = rqdatac.get_ex_factor(order_book_ids=stock_list, start_date=start_date, end_date=end_date)
    logger.info(f"  拉取完成: {df.shape[0]} 行")
    return df


def fetch_from_ricequant(start_date: str = "2016-01-01", end_date: str = "2025-12-31") -> Dict:
    """完整拉取流程"""
    if not init_rqdatac():
        raise RuntimeError("无法连接 Ricequant")

    # 获取成分股 (CSI300 + CSI500)
    csi300 = get_index_components("000300.XSHG", end_date)
    csi500 = get_index_components("000905.XSHG", end_date)
    stock_list = sorted(set(csi300 + csi500))
    logger.info(f"合并后: {len(stock_list)} 只股票")

    # 拉取数据
    bars_df = fetch_daily_bars(stock_list, start_date, end_date)
    adj_df = fetch_adjust_factor(stock_list, start_date, end_date)

    import rqdatac
    logger.info(f"拉取 CSI300 指数日线: 000300.XSHG {start_date} ~ {end_date}")
    idx_df = rqdatac.get_price(
        order_book_ids=["000300.XSHG"],
        start_date=start_date,
        end_date=end_date,
        frequency="1d",
        fields=["open", "high", "low", "close", "volume", "total_turnover"],
        adjust_type="none",
        expect_df=True,
    )
    logger.info(f"  CSI300 行数: {idx_df.shape[0]}")

    # 保存
    bars_path = os.path.join(RAW_DIR, "daily_bars.parquet")
    adj_path = os.path.join(RAW_DIR, "adjust_factor.parquet")
    idx_path = os.path.join(RAW_DIR, "csi300_index.parquet")
    bars_df.to_parquet(bars_path)
    adj_df.to_parquet(adj_path)
    idx_df.to_parquet(idx_path)

    logger.info(f"✓ 原始数据已保存: {bars_path}, {adj_path}, {idx_path}")
    return {"bars_path": bars_path, "adj_path": adj_path, "idx_path": idx_path,
            "stock_list": stock_list}


# ============================================================================
# 第二步: 转换为 Per-Stock CSV (与原版一致)
# ============================================================================
def rq_code_to_qlib(rq_code: str) -> str:
    """'000001.XSHE' -> 'SZ000001'"""
    code, exchange = rq_code.split(".")
    return f"SZ{code}" if exchange == "XSHE" else f"SH{code}"


def build_daily_adj_factor(adj_path: str, bars_df: pd.DataFrame) -> pd.Series:
    """将事件型复权因子展开为每日序列"""
    logger.info("构建每日复权因子...")
    adj_df = pd.read_parquet(adj_path).reset_index()

    adj_events = adj_df[["ex_date", "order_book_id", "ex_cum_factor"]].copy()
    adj_events.columns = ["date", "order_book_id", "factor"]
    adj_events = adj_events.set_index(["order_book_id", "date"]).sort_index()

    factor_series = pd.Series(1.0, index=bars_df.index, name="factor")
    common_idx = factor_series.index.intersection(adj_events.index)
    if len(common_idx) > 0:
        factor_series.loc[common_idx] = adj_events.loc[common_idx, "factor"]

    factor_filled = factor_series.groupby(level="order_book_id").ffill().fillna(1.0)
    logger.info(f"  完成: {factor_filled.notna().sum()} / {len(factor_filled)} 非空")
    return factor_filled


def convert_to_per_stock_csv(bars_path: str, adj_path: str) -> str:
    """拆分为 per-stock CSV"""
    logger.info("转换为 per-stock CSV...")

    bars_df = pd.read_parquet(bars_path)
    daily_factor = build_daily_adj_factor(adj_path, bars_df)

    stock_list = bars_df.index.get_level_values("order_book_id").unique()
    logger.info(f"  处理 {len(stock_list)} 只股票...")

    for i, stock_rq in enumerate(stock_list):
        stock_data = bars_df.loc[stock_rq].copy().sort_index()

        qlib_df = pd.DataFrame(index=stock_data.index)
        qlib_df.index.name = "date"
        qlib_df["open"] = stock_data["open"]
        qlib_df["close"] = stock_data["close"]
        qlib_df["high"] = stock_data["high"]
        qlib_df["low"] = stock_data["low"]
        qlib_df["volume"] = stock_data["volume"]
        if "total_turnover" in stock_data.columns:
            qlib_df["amount"] = stock_data["total_turnover"]
        if "amount" in qlib_df.columns:
            v = qlib_df["volume"].replace(0, np.nan)
            qlib_df["vwap"] = qlib_df["amount"] / v
            qlib_df["vwap"] = qlib_df["vwap"].ffill().bfill()
        else:
            qlib_df["vwap"] = np.nan
        try:
            qlib_df["factor"] = daily_factor.loc[stock_rq].values
        except KeyError:
            qlib_df["factor"] = 1.0

        qlib_df.index = pd.to_datetime(qlib_df.index).strftime("%Y-%m-%d")

        qlib_code = rq_code_to_qlib(stock_rq)
        csv_path = os.path.join(CSV_DIR, f"{qlib_code}.csv")
        qlib_df.to_csv(csv_path, index=True, index_label="date")

        if (i + 1) % 100 == 0:
            logger.info(f"    已转换 {i+1}/{len(stock_list)}")

    logger.info(f"✓ CSV 转换完成: {len(stock_list)} 只股票 -> {CSV_DIR}")
    return CSV_DIR


def convert_index_to_csv(idx_path: str) -> None:
    """将 CSI300 指数转成 Qlib 风格的 SH000300.csv"""
    logger.info("转换 CSI300 指数为 Qlib CSV...")

    idx_df = pd.read_parquet(idx_path)
    idx_df = idx_df.reset_index()
    idx_df = idx_df[idx_df["order_book_id"] == "000300.XSHG"].copy()
    idx_df = idx_df.sort_values("date")

    qlib_df = pd.DataFrame()
    qlib_df["date"] = pd.to_datetime(idx_df["date"]).dt.strftime("%Y-%m-%d")
    qlib_df["open"] = idx_df["open"].values
    qlib_df["close"] = idx_df["close"].values
    qlib_df["high"] = idx_df["high"].values
    qlib_df["low"] = idx_df["low"].values
    qlib_df["volume"] = idx_df.get("volume", 0).values

    if "total_turnover" in idx_df.columns:
        qlib_df["amount"] = idx_df["total_turnover"].values
    else:
        qlib_df["amount"] = 0.0

    qlib_df["factor"] = 1.0

    v = qlib_df["volume"].replace(0, np.nan)
    qlib_df["vwap"] = (qlib_df["amount"] / v).replace([np.inf, -np.inf], np.nan)
    qlib_df["vwap"] = qlib_df["vwap"].ffill().bfill()

    csv_path = os.path.join(CSV_DIR, "SH000300.csv")
    qlib_df.to_csv(csv_path, index=False)
    logger.info(f"✓ CSI300 已保存为: {csv_path}, 行数={len(qlib_df)}")


# ============================================================================
# 第三步: 生成 Qlib 元数据 (calendar, instruments, bench_nav)
# ============================================================================
def generate_qlib_metadata(csv_dir: str, qlib_dir: str):
    """生成 Qlib 需要的 calendar、instruments 和 bench_nav 文件"""
    logger.info("生成 Qlib 元数据...")

    csv_files = [f for f in os.listdir(csv_dir) if f.endswith(".csv")]
    all_dates = set()
    instruments_all = []
    instruments_csi300 = []

    for fname in csv_files:
        stock_code = fname.replace(".csv", "")
        df = pd.read_csv(os.path.join(csv_dir, fname), usecols=["date"])
        dates = sorted(df["date"].tolist())

        if len(dates) > 0:
            all_dates.update(dates)
            instruments_all.append(f"{stock_code}\t{dates[0]}\t{dates[-1]}")
            # 除 SH000300 指数外的都算 csi300 股票池
            if stock_code != "SH000300":
                instruments_csi300.append(f"{stock_code}\t{dates[0]}\t{dates[-1]}")

    # ── calendar ──
    cal_dir = os.path.join(qlib_dir, "calendars")
    os.makedirs(cal_dir, exist_ok=True)
    cal_path = os.path.join(cal_dir, "day.txt")
    sorted_dates = sorted(all_dates)
    with open(cal_path, "w") as f:
        for d in sorted_dates:
            f.write(f"{d}\n")
    logger.info(f"  calendar: {len(sorted_dates)} 个交易日")

    # ── instruments/all.txt ──
    inst_dir = os.path.join(qlib_dir, "instruments")
    os.makedirs(inst_dir, exist_ok=True)
    with open(os.path.join(inst_dir, "all.txt"), "w") as f:
        f.write("\n".join(sorted(instruments_all)) + "\n")
    logger.info(f"  instruments/all.txt: {len(instruments_all)} 只 (含 SH000300)")

    # ── instruments/csi300.txt ──
    with open(os.path.join(inst_dir, "csi300.txt"), "w") as f:
        f.write("\n".join(sorted(instruments_csi300)) + "\n")
    logger.info(f"  instruments/csi300.txt: {len(instruments_csi300)} 只")

    # ── bench_nav_sh000300.csv (供 backtest 外部基准叠加) ──
    idx_csv = os.path.join(csv_dir, "SH000300.csv")
    if os.path.exists(idx_csv):
        idx_df = pd.read_csv(idx_csv)
        if "close" in idx_df.columns:
            base = idx_df["close"].iloc[0]
            idx_df["bench_nav"] = idx_df["close"] / base
            bench_out = os.path.join(DATA_DIR, "bench_nav_sh000300.csv")
            idx_df[["date", "bench_nav"]].to_csv(bench_out, index=False)
            logger.info(f"  bench_nav: {bench_out} ({len(idx_df)} 行)")

    return sorted_dates


# ============================================================================
# 第四步: CSV -> Qlib 二进制 (原生 Python, 不依赖 dump_bin.py)
#
# Qlib 0.9.6 二进制格式 (每个 field 一个 .day.bin):
#   - 前 4 字节: float32 格式的 start_index (该股票在 calendar 中的起始偏移)
#   - 后续 N*4 字节: float32 数组 (按 calendar 顺序, 缺失填 NaN)
#   - 目录名必须全小写 (file_storage.py 用 instrument.lower())
# ============================================================================
def dump_to_qlib_bin_native(csv_dir: str, qlib_dir: str, calendar: List[str]):
    """
    将 per-stock CSV 直接转为 Qlib 0.9.6 兼容的二进制文件.
    不依赖外部 dump_bin.py, 不会再出现大小写 / header 问题.
    """
    logger.info("转换 CSV -> Qlib binary (原生写入)...")

    features_dir = os.path.join(qlib_dir, "features")
    os.makedirs(features_dir, exist_ok=True)

    cal_map = {d: i for i, d in enumerate(calendar)}
    n_cal = len(calendar)

    csv_files = sorted([f for f in os.listdir(csv_dir) if f.endswith(".csv")])
    logger.info(f"  待转换: {len(csv_files)} 个 CSV, calendar={n_cal} 天")

    converted = 0
    for i, fname in enumerate(csv_files):
        symbol = fname.replace(".csv", "")
        csv_path = os.path.join(csv_dir, fname)

        df = pd.read_csv(csv_path)
        date_col = "date" if "date" in df.columns else df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
        df = df.set_index(date_col)

        # 找到该股票在 calendar 中的实际日期范围
        valid_dates = [d for d in df.index if d in cal_map]
        if not valid_dates:
            continue

        start_date = min(valid_dates)
        end_date = max(valid_dates)
        start_idx = cal_map[start_date]
        end_idx = cal_map[end_date]
        n_days = end_idx - start_idx + 1

        # ── 关键: 目录名小写 ──
        sym_dir = os.path.join(features_dir, symbol.lower())
        os.makedirs(sym_dir, exist_ok=True)

        for field in FIELDS:
            arr = np.full(n_days, np.nan, dtype=np.float32)

            if field in df.columns:
                for date_str, value in df[field].items():
                    if date_str in cal_map:
                        idx = cal_map[date_str] - start_idx
                        if 0 <= idx < n_days:
                            try:
                                arr[idx] = np.float32(value)
                            except (ValueError, TypeError):
                                pass

            bin_path = os.path.join(sym_dir, f"{field}.day.bin")
            with open(bin_path, "wb") as fp:
                # ── 关键: 4 字节 float32 header = start_index ──
                fp.write(struct.pack("<f", float(start_idx)))
                fp.write(arr.tobytes())

        converted += 1
        if (i + 1) % 100 == 0:
            logger.info(f"    进度: {i+1}/{len(csv_files)} ({converted} converted)")

    logger.info(f"✓ binary 转换完成: {converted} 只股票/指数 -> {features_dir}")
    logger.info(f"  格式: 小写目录 + 4字节 float32 header + float32 数据")


# ============================================================================
# 第五步: 验证 Qlib 数据 (使用 D.features 实际读取)
# ============================================================================
def verify_qlib_data(qlib_dir: str) -> bool:
    """验证 Qlib 数据完整性: 确保 D.features() 能读出数据"""
    logger.info("验证 Qlib 数据...")

    try:
        import qlib
        from qlib.config import REG_CN
        qlib.init(provider_uri=qlib_dir, region=REG_CN)
        from qlib.data import D

        # 1) instruments 可读
        inst_list = D.list_instruments(D.instruments("all"), as_list=True)
        logger.info(f"  ✓ instruments: {len(inst_list)} 只")
        if not inst_list:
            raise RuntimeError("instruments 为空!")

        # 2) 随机抽几只股票测试 D.features()
        test_syms = [s for s in inst_list if s != "SH000300"][:3]
        test_syms.append("SH000300")  # 也测 benchmark

        for sym in test_syms:
            df = D.features(
                [sym],
                ["$close", "$volume"],
                start_time="2020-01-02",
                end_time="2020-01-10",
            )
            if len(df) > 0:
                logger.info(f"  ✓ {sym}: {len(df)} 行, close={df['$close'].iloc[0]:.2f}")
            else:
                logger.warning(f"  ⚠ {sym}: 返回 0 行 (可能该日期范围无数据)")

        # 3) 全市场测试
        all_df = D.features(
            D.instruments("all"),
            ["$close"],
            start_time="2020-01-02",
            end_time="2020-01-02",
        )
        logger.info(f"  ✓ 全市场 2020-01-02: {len(all_df)} 只有数据")

        if len(all_df) == 0:
            logger.error("  ✗ 全市场返回 0 行! binary 格式可能有问题")
            return False

        return True

    except Exception as e:
        logger.error(f"  ✗ 验证失败: {e}")
        import traceback
        traceback.print_exc()
        return False


# ============================================================================
# 主流程
# ============================================================================
def full_pipeline(start_date: str = "2016-01-01", end_date: str = "2025-12-31"):
    """完整流程: Ricequant -> CSV -> Qlib binary"""
    logger.info("=" * 60)
    logger.info("AlphaFactory 数据管道 v2 (Qlib 0.9.6 兼容)")
    logger.info("=" * 60)

    # Step 1: 拉取数据
    logger.info("\n[Step 1/5] 从 Ricequant 拉取数据...")
    result = fetch_from_ricequant(start_date, end_date)

    # Step 2: 转换为 CSV
    logger.info("\n[Step 2/5] 转换为 per-stock CSV...")
    convert_to_per_stock_csv(result["bars_path"], result["adj_path"])
    convert_index_to_csv(result["idx_path"])

    # Step 3: 生成元数据 (calendar, instruments, bench_nav)
    logger.info("\n[Step 3/5] 生成 Qlib 元数据...")
    calendar = generate_qlib_metadata(CSV_DIR, QLIB_DIR)

    # Step 4: CSV -> Qlib binary (原生 Python, 不依赖 dump_bin.py)
    logger.info("\n[Step 4/5] 转换为 Qlib binary...")
    dump_to_qlib_bin_native(CSV_DIR, QLIB_DIR, calendar)

    # Step 5: 验证
    logger.info("\n[Step 5/5] 验证 Qlib 数据...")
    if verify_qlib_data(QLIB_DIR):
        logger.info("\n" + "=" * 60)
        logger.info("✓ 数据管道完成！")
        logger.info(f"  Qlib binary: {QLIB_DIR}")
        logger.info(f"  bench_nav:   {DATA_DIR}/bench_nav_sh000300.csv")
        logger.info(f"  格式: 小写目录 + float32 header (兼容 Qlib 0.9.6)")
        logger.info("=" * 60)
    else:
        logger.error("\n✗ 验证失败, 请检查数据!")
        sys.exit(1)


def convert_only_pipeline():
    """跳过拉取, 仅从 raw/ parquet 重新转换 (用于修复格式)"""
    logger.info("=" * 60)
    logger.info("AlphaFactory 数据管道 v2 — 仅转换模式")
    logger.info("=" * 60)

    bars_path = os.path.join(RAW_DIR, "daily_bars.parquet")
    adj_path = os.path.join(RAW_DIR, "adjust_factor.parquet")
    idx_path = os.path.join(RAW_DIR, "csi300_index.parquet")

    for p in [bars_path, adj_path, idx_path]:
        if not os.path.exists(p):
            logger.error(f"✗ 未找到: {p}")
            logger.error("  请先运行 --action full 拉取数据")
            sys.exit(1)

    logger.info("\n[Step 1/4] 转换为 per-stock CSV...")
    convert_to_per_stock_csv(bars_path, adj_path)
    convert_index_to_csv(idx_path)

    logger.info("\n[Step 2/4] 生成 Qlib 元数据...")
    calendar = generate_qlib_metadata(CSV_DIR, QLIB_DIR)

    logger.info("\n[Step 3/4] 转换为 Qlib binary...")
    dump_to_qlib_bin_native(CSV_DIR, QLIB_DIR, calendar)

    logger.info("\n[Step 4/4] 验证 Qlib 数据...")
    if verify_qlib_data(QLIB_DIR):
        logger.info("\n✓ 转换完成！")
    else:
        logger.error("\n✗ 验证失败!")
        sys.exit(1)


# ============================================================================
# 命令行入口
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AlphaFactory 统一数据管道 v2")
    parser.add_argument("--start", default="2016-01-01", help="起始日期")
    parser.add_argument("--end", default="2025-12-31", help="结束日期")
    parser.add_argument("--action", default="full",
                        choices=["full", "test", "convert_only"],
                        help="full=完整流程, test=仅测试连接, convert_only=跳过拉取仅转换")
    args = parser.parse_args()

    if args.action == "test":
        if init_rqdatac():
            print("✓ Ricequant 连接成功")
            sys.exit(0)
        else:
            print("✗ Ricequant 连接失败")
            sys.exit(1)
    elif args.action == "convert_only":
        convert_only_pipeline()
    else:
        full_pipeline(args.start, args.end)