#!/usr/bin/env python3
"""
AlphaFactory - Layer 2: 因子池 (Factor Zoo) 统一管理
==================================================
所有挖掘通道 (A/B/C/D) 产出的因子在此汇聚, 支持:
  1. 入库 (register): 将因子元数据 + 值写入 zoo/
  2. 查重 (deduplicate): 基于 IC 序列相关性去重
  3. 查询 (query): 按 IC / ICIR / 通道 / 日期等过滤
  4. 导出 (export): 输出供回测 / 组合优化的因子矩阵
  5. 衰减标记 (mark_decay): 标记衰减因子, 触发重新挖掘

存储结构:
  factors/zoo/
    registry.json          ← 所有因子的索引 (轻量 meta 列表)
    {factor_id}.parquet    ← 因子值 DataFrame (index=datetime, columns=stock)
    {factor_id}_ic.parquet ← 因子逐日 IC 序列

设计原则:
  - 文件级存储, 不依赖数据库
  - registry.json 作为唯一索引 (原子读写)
  - 增量追加: 每次 register 只追加, 不覆盖
  - 并发安全: filelock (如需) 或单进程调用
"""
import os
import sys
import json
import hashlib
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import PROJECT_ROOT, ZOO_DIR
# ZOO_DIR imported from config.settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("factor_pool")


# =========================================================================
# 1. 因子 ID 生成
# =========================================================================
def _make_factor_id(channel: str, expression: str) -> str:
    """
    生成唯一因子 ID: {channel}_{hash[:8]}
    同一表达式不管运行几次, ID 都相同 → 天然去重
    """
    h = hashlib.md5(expression.encode()).hexdigest()[:8]
    return f"{channel}_{h}"


# =========================================================================
# 2. Registry 读写 (registry.json)
# =========================================================================
def _load_registry(zoo_dir: str = None) -> List[Dict]:
    """加载因子索引"""
    zoo_dir = zoo_dir or str(ZOO_DIR)
    path = os.path.join(zoo_dir, "registry.json")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_registry(registry: List[Dict], zoo_dir: str = None):
    """保存因子索引 (原子写: 先写 tmp 再 rename)"""
    zoo_dir = zoo_dir or str(ZOO_DIR)
    os.makedirs(zoo_dir, exist_ok=True)
    path = os.path.join(zoo_dir, "registry.json")
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def _registry_to_df(registry: List[Dict]) -> pd.DataFrame:
    """索引转 DataFrame (方便查询)"""
    if not registry:
        return pd.DataFrame()
    return pd.DataFrame(registry)


# =========================================================================
# 3. 核心操作: register / query / deduplicate / export
# =========================================================================
def register_factor(
    expression: str,
    channel: str,
    values: Optional[pd.DataFrame] = None,
    ic_series: Optional[pd.Series] = None,
    metadata: Optional[Dict] = None,
    zoo_dir: str = None,
    overwrite: bool = False,
) -> str:
    """
    注册一个因子到因子池

    Parameters
    ----------
    expression : str
        因子公式 (如 "cs_rank(log(div(low, close)))")
    channel : str
        来源通道: channel_a / channel_b / channel_c / channel_d
    values : DataFrame, optional
        因子值 (index=datetime, columns=stock_code)
    ic_series : Series, optional
        逐日 Rank IC 序列
    metadata : dict, optional
        额外元数据 (rank_ic, icir, complexity, train_ic, test_ic, ...)
    zoo_dir : str, optional
        因子池目录
    overwrite : bool
        如果因子已存在, 是否覆盖

    Returns
    -------
    factor_id : str
    """
    zoo_dir = zoo_dir or str(ZOO_DIR)
    os.makedirs(zoo_dir, exist_ok=True)

    factor_id = _make_factor_id(channel, expression)
    registry = _load_registry(zoo_dir)

    # 检查是否已存在
    existing_ids = {r["factor_id"] for r in registry}
    if factor_id in existing_ids:
        if not overwrite:
            # 即使跳过注册, 也检查是否需要补存值/IC
            val_path = os.path.join(zoo_dir, f"{factor_id}.parquet")
            if values is not None and not os.path.exists(val_path):
                values.to_parquet(val_path)
                logger.info(f"补存因子值: {factor_id}")
                # 更新 registry 中的 has_values
                for r in registry:
                    if r["factor_id"] == factor_id:
                        r["has_values"] = True
                        r["n_dates"] = int(len(values))
                        r["n_stocks"] = int(len(values.columns))
                        break
                _save_registry(registry, zoo_dir)

            ic_path = os.path.join(zoo_dir, f"{factor_id}_ic.parquet")
            if ic_series is not None and not os.path.exists(ic_path):
                ic_series.to_frame("rank_ic").to_parquet(ic_path)
                logger.info(f"补存 IC 序列: {factor_id}")
                for r in registry:
                    if r["factor_id"] == factor_id:
                        r["has_ic_series"] = True
                        break
                _save_registry(registry, zoo_dir)

            logger.info(f"因子已存在, 跳过: {factor_id} ({expression})")
            return factor_id
        else:
            # 移除旧记录
            registry = [r for r in registry if r["factor_id"] != factor_id]
            logger.info(f"覆盖已有因子: {factor_id}")

    # 构建 meta
    meta = {
        "factor_id": factor_id,
        "expression": expression,
        "channel": channel,
        "registered_at": datetime.now().isoformat(),
        "status": "active",  # active / decayed / deprecated
    }
    if metadata:
        # 只保存可序列化的字段
        for k, v in metadata.items():
            if isinstance(v, (int, float, str, bool, type(None))):
                meta[k] = v

    # 保存因子值
    if values is not None:
        pq_path = os.path.join(zoo_dir, f"{factor_id}.parquet")
        values.to_parquet(pq_path)
        meta["has_values"] = True
        meta["n_dates"] = int(len(values))
        meta["n_stocks"] = int(len(values.columns))
        meta["date_range"] = [
            str(values.index.min())[:10],
            str(values.index.max())[:10],
        ]
    else:
        meta["has_values"] = False

    # 保存 IC 序列
    if ic_series is not None:
        ic_path = os.path.join(zoo_dir, f"{factor_id}_ic.parquet")
        ic_series.to_frame("rank_ic").to_parquet(ic_path)
        meta["has_ic_series"] = True
        meta["mean_ic"] = float(ic_series.mean())
        meta["ic_std"] = float(ic_series.std())
        meta["icir"] = float(ic_series.mean() / ic_series.std()) if ic_series.std() > 0 else 0.0
    else:
        meta["has_ic_series"] = False

    registry.append(meta)
    _save_registry(registry, zoo_dir)

    logger.info(f"✅ 因子入库: {factor_id} | {expression} | channel={channel}")
    return factor_id


def register_batch_from_channel(
    channel_dir: str,
    channel: str = "channel_c",
    zoo_dir: str = None,
) -> List[str]:
    """
    批量导入某通道的因子 (从 *_meta.json 文件)
    适用于 GP 挖掘后的 factors/channel_c/ 目录

    Parameters
    ----------
    channel_dir : str
        通道因子目录 (含 *_meta.json)
    channel : str
        通道名
    zoo_dir : str, optional

    Returns
    -------
    list of factor_ids
    """
    import glob

    meta_files = sorted(glob.glob(os.path.join(channel_dir, "*_meta.json")))
    if not meta_files:
        logger.warning(f"未找到因子 meta 文件: {channel_dir}")
        return []

    factor_ids = []
    for mf in meta_files:
        # 跳过 validation_report.json
        if "validation_report" in mf:
            continue
        with open(mf, "r") as f:
            meta = json.load(f)

        expression = meta.get("expression", "")
        if not expression:
            continue

        # 收集元数据
        metadata = {}
        for k in ["rank_ic", "ic_stability", "complexity", "name"]:
            if k in meta:
                metadata[k] = meta[k]

        # 尝试加载 validation_report 中的补充信息
        report_path = os.path.join(channel_dir, "validation_report.json")
        if os.path.exists(report_path):
            with open(report_path) as f:
                reports = json.load(f)
            for r in reports:
                if r.get("expression") == expression:
                    for k in ["train_ic", "train_icir", "test_ic", "test_icir", "ic_decay", "dsr"]:
                        if k in r:
                            metadata[k] = r[k]
                    break

        fid = register_factor(
            expression=expression,
            channel=channel,
            metadata=metadata,
            zoo_dir=zoo_dir,
        )
        factor_ids.append(fid)

    logger.info(f"批量入库完成: {len(factor_ids)} 个因子 from {channel_dir}")
    return factor_ids


def query_factors(
    channel: str = None,
    min_ic: float = None,
    min_icir: float = None,
    status: str = "active",
    sort_by: str = "test_ic",
    ascending: bool = False,
    zoo_dir: str = None,
) -> pd.DataFrame:
    """
    查询因子池

    Parameters
    ----------
    channel : str, optional
        过滤通道
    min_ic : float, optional
        最小 IC 阈值
    min_icir : float, optional
        最小 ICIR 阈值
    status : str
        因子状态 (active / decayed / deprecated / None=全部)
    sort_by : str
        排序字段
    ascending : bool
        升序/降序

    Returns
    -------
    DataFrame: 查询结果
    """
    zoo_dir = zoo_dir or str(ZOO_DIR)
    registry = _load_registry(zoo_dir)
    df = _registry_to_df(registry)

    if df.empty:
        return df

    if channel:
        df = df[df["channel"] == channel]
    if status:
        df = df[df["status"] == status]
    if min_ic is not None and "test_ic" in df.columns:
        df = df[df["test_ic"].fillna(0) >= min_ic]
    if min_icir is not None and "test_icir" in df.columns:
        df = df[df["test_icir"].fillna(0) >= min_icir]

    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=ascending, na_position="last")

    return df.reset_index(drop=True)


def deduplicate(
    corr_threshold: float = 0.95,
    keep: str = "best_ic",
    zoo_dir: str = None,
) -> List[str]:
    """
    因子池去重: 基于 IC 序列相关性

    Parameters
    ----------
    corr_threshold : float
        IC 序列相关超过此阈值的因子对, 保留更好的那个
    keep : str
        "best_ic" — 保留 IC 更高的
        "simplest" — 保留复杂度更低的
    zoo_dir : str

    Returns
    -------
    deprecated_ids : list
        被标记为 deprecated 的因子 ID
    """
    zoo_dir = zoo_dir or str(ZOO_DIR)
    registry = _load_registry(zoo_dir)
    active = [r for r in registry if r.get("status") == "active"]

    if len(active) < 2:
        return []

    # 加载所有有 IC 序列的因子
    ic_data = {}
    for r in active:
        ic_path = os.path.join(zoo_dir, f"{r['factor_id']}_ic.parquet")
        if os.path.exists(ic_path):
            ic_df = pd.read_parquet(ic_path)
            ic_data[r["factor_id"]] = ic_df["rank_ic"]

    if len(ic_data) < 2:
        logger.info("IC 序列不足, 跳过去重 (使用表达式哈希天然去重)")
        return []

    # 计算 IC 序列相关矩阵
    ic_df = pd.DataFrame(ic_data)
    corr_mat = ic_df.corr()

    deprecated = set()
    factor_ids = list(ic_data.keys())
    id_to_meta = {r["factor_id"]: r for r in active}

    for i in range(len(factor_ids)):
        if factor_ids[i] in deprecated:
            continue
        for j in range(i + 1, len(factor_ids)):
            if factor_ids[j] in deprecated:
                continue
            if abs(corr_mat.loc[factor_ids[i], factor_ids[j]]) >= corr_threshold:
                # 决定淘汰哪个
                mi = id_to_meta[factor_ids[i]]
                mj = id_to_meta[factor_ids[j]]
                if keep == "best_ic":
                    ic_i = mi.get("test_ic", mi.get("rank_ic", 0)) or 0
                    ic_j = mj.get("test_ic", mj.get("rank_ic", 0)) or 0
                    loser = factor_ids[j] if ic_i >= ic_j else factor_ids[i]
                else:  # simplest
                    c_i = mi.get("complexity", 99)
                    c_j = mj.get("complexity", 99)
                    loser = factor_ids[j] if c_i <= c_j else factor_ids[i]

                deprecated.add(loser)
                logger.info(
                    f"去重: {factor_ids[i]} vs {factor_ids[j]}, "
                    f"corr={corr_mat.loc[factor_ids[i], factor_ids[j]]:.3f}, "
                    f"淘汰 {loser}"
                )

    # 更新 registry
    for r in registry:
        if r["factor_id"] in deprecated:
            r["status"] = "deprecated"
            r["deprecated_reason"] = "duplicate"
    _save_registry(registry, zoo_dir)

    logger.info(f"去重完成: {len(deprecated)} 个因子被标记为 deprecated")
    return list(deprecated)


def mark_decay(
    factor_id: str,
    reason: str = "ic_decay",
    zoo_dir: str = None,
):
    """
    标记因子为衰减状态

    Parameters
    ----------
    factor_id : str
    reason : str
        衰减原因: ic_decay / regime_change / delisted
    """
    zoo_dir = zoo_dir or str(ZOO_DIR)
    registry = _load_registry(zoo_dir)
    for r in registry:
        if r["factor_id"] == factor_id:
            r["status"] = "decayed"
            r["decay_reason"] = reason
            r["decayed_at"] = datetime.now().isoformat()
            logger.info(f"⚠️ 因子标记衰减: {factor_id}, 原因: {reason}")
            break
    _save_registry(registry, zoo_dir)


def export_factor_matrix(
    factor_ids: List[str] = None,
    start_date: str = None,
    end_date: str = None,
    zoo_dir: str = None,
) -> pd.DataFrame:
    """
    导出多因子矩阵 (供组合优化使用)

    Parameters
    ----------
    factor_ids : list, optional
        指定因子 ID 列表 (默认所有 active + has_values)
    start_date, end_date : str, optional
        日期范围过滤

    Returns
    -------
    DataFrame: MultiIndex (datetime, stock) × factor_id
    """
    zoo_dir = zoo_dir or str(ZOO_DIR)
    registry = _load_registry(zoo_dir)

    if factor_ids is None:
        factor_ids = [
            r["factor_id"]
            for r in registry
            if r.get("status") == "active" and r.get("has_values")
        ]

    result_parts = []
    for fid in factor_ids:
        pq_path = os.path.join(zoo_dir, f"{fid}.parquet")
        if not os.path.exists(pq_path):
            continue
        df = pd.read_parquet(pq_path)
        if start_date:
            df = df[df.index >= start_date]
        if end_date:
            df = df[df.index <= end_date]
        # Stack → MultiIndex (datetime, stock)
        stacked = df.stack()
        stacked.name = fid
        result_parts.append(stacked)

    if not result_parts:
        return pd.DataFrame()
    return pd.concat(result_parts, axis=1)


def get_pool_summary(zoo_dir: str = None) -> Dict:
    """
    获取因子池摘要

    Returns
    -------
    dict: {total, active, decayed, deprecated, by_channel, top_factors}
    """
    zoo_dir = zoo_dir or str(ZOO_DIR)
    registry = _load_registry(zoo_dir)

    summary = {
        "total": len(registry),
        "active": sum(1 for r in registry if r.get("status") == "active"),
        "decayed": sum(1 for r in registry if r.get("status") == "decayed"),
        "deprecated": sum(1 for r in registry if r.get("status") == "deprecated"),
        "by_channel": {},
        "top_factors": [],
    }

    # 按通道统计
    for r in registry:
        ch = r.get("channel", "unknown")
        if ch not in summary["by_channel"]:
            summary["by_channel"][ch] = 0
        summary["by_channel"][ch] += 1

    # Top 因子 (按 test_ic 排序)
    active = [r for r in registry if r.get("status") == "active"]
    active.sort(key=lambda x: abs(x.get("test_ic", 0) or 0), reverse=True)
    for r in active[:10]:
        summary["top_factors"].append({
            "factor_id": r["factor_id"],
            "expression": r.get("expression", ""),
            "channel": r.get("channel", ""),
            "test_ic": r.get("test_ic"),
            "test_icir": r.get("test_icir"),
        })

    return summary


def print_pool_summary(zoo_dir: str = None):
    """打印因子池摘要"""
    s = get_pool_summary(zoo_dir)
    print(f"\n{'='*60}")
    print(f"因子池摘要 (Factor Zoo)")
    print(f"{'='*60}")
    print(f"  总计: {s['total']} | 活跃: {s['active']} | 衰减: {s['decayed']} | 去重淘汰: {s['deprecated']}")
    print(f"  按通道: {s['by_channel']}")
    if s["top_factors"]:
        print(f"\n  Top 因子:")
        for i, f in enumerate(s["top_factors"]):
            print(f"    #{i+1}: [{f['channel']}] {f['expression']}"
                  f"  test_ic={f.get('test_ic', 'N/A')}  icir={f.get('test_icir', 'N/A')}")
    print(f"{'='*60}\n")


# =========================================================================
# CLI 入口
# =========================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AlphaFactory 因子池管理")
    sub = parser.add_subparsers(dest="command")

    # 批量导入
    p_import = sub.add_parser("import", help="从通道目录批量导入因子")
    p_import.add_argument("--channel-dir", required=True)
    p_import.add_argument("--channel", default="channel_c")

    # 查询
    p_query = sub.add_parser("query", help="查询因子池")
    p_query.add_argument("--channel", default=None)
    p_query.add_argument("--min-ic", type=float, default=None)
    p_query.add_argument("--status", default="active")

    # 去重
    p_dedup = sub.add_parser("dedup", help="因子去重")
    p_dedup.add_argument("--threshold", type=float, default=0.95)

    # 摘要
    p_summary = sub.add_parser("summary", help="显示因子池摘要")

    args = parser.parse_args()

    if args.command == "import":
        ids = register_batch_from_channel(args.channel_dir, args.channel)
        print(f"导入 {len(ids)} 个因子: {ids}")

    elif args.command == "query":
        df = query_factors(channel=args.channel, min_ic=args.min_ic, status=args.status)
        print(df.to_string())

    elif args.command == "dedup":
        deprecated = deduplicate(corr_threshold=args.threshold)
        print(f"淘汰 {len(deprecated)} 个重复因子: {deprecated}")

    elif args.command == "summary":
        print_pool_summary()

    else:
        print_pool_summary()
