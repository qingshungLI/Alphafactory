#!/usr/bin/env python3
"""
AlphaFactory — 多策略回测引擎 (Strategy Lab)
==============================================
广泛测试不同信号 × 调仓频率 × 持仓数量 × Kelly 系数的组合,
所有结果保存为结构化 JSON + NAV parquet, 供 Dashboard 展示.

信号源:
  - mega_alpha: 组合因子信号
  - 单因子: zoo 中 ICIR 最高的个股因子

策略维度:
  - 调仓频率: 日 (D) / 周 (W) / 双周 (BW) / 月 (M)
  - 持仓数: 20 / 30 / 50
  - Kelly: 0.5 / 1.0
  - 换手限制: 不限 / 30%

用法:
    cd /dev/shm/alphafactory
    python scripts/backtest/multi_strategy_backtest.py
    python scripts/backtest/multi_strategy_backtest.py --quick   # 仅核心组合
"""
import argparse, json, os, sys, time, warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory"))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from config.settings import (
    VALIDATED_DIR, ZOO_DIR, QLIB_URI,
    BACKTEST_START, BACKTEST_END, BACKTEST_COST_RATE,
)

RESULTS_DIR = VALIDATED_DIR / "strategy_lab"


# =====================================================================
# 1. 数据加载
# =====================================================================

def init_qlib():
    """初始化 Qlib (带 benchmark patch)."""
    import qlib
    from qlib.config import REG_CN
    try:
        qlib.init(provider_uri=str(QLIB_URI), region=REG_CN)
    except Exception:
        pass
    # patch benchmark
    try:
        import qlib.backtest.report as _report
        _orig = _report.PortfolioMetrics.init_bench
        def _safe(self, freq, benchmark_config):
            try: _orig(self, freq=freq, benchmark_config=benchmark_config)
            except (ValueError, KeyError): self.bench = pd.Series(dtype=float)
        _report.PortfolioMetrics.init_bench = _safe
    except Exception:
        pass


def load_returns() -> pd.DataFrame:
    """加载日收益率矩阵 (date × stock)."""
    from qlib.data import D
    df = D.features(
        D.instruments("all"),
        ["Ref($close,-1)/$close-1"],
        start_time=BACKTEST_START, end_time=BACKTEST_END, freq="day",
    )
    df.columns = ["ret"]
    return df["ret"].unstack(level="instrument")


def load_mega_alpha() -> pd.DataFrame:
    """加载 Mega-Alpha 信号矩阵."""
    pq = VALIDATED_DIR / "mega_alpha.parquet"
    if not pq.exists():
        raise FileNotFoundError(f"未找到: {pq}")
    return pd.read_parquet(pq)


def load_top_factors(n: int = 5) -> Dict[str, pd.DataFrame]:
    """从 zoo registry 加载 ICIR 最高的 n 个单因子."""
    reg_path = ZOO_DIR / "registry.json"
    if not reg_path.exists():
        return {}
    raw = json.load(open(reg_path))
    registry = raw if isinstance(raw, list) else list(raw.values())

    # 按 |ICIR| 排序
    scored = []
    for r in registry:
        icir = abs(r.get("icir", 0))
        fid = r.get("factor_id", "")
        val_path = ZOO_DIR / f"{fid}.parquet"
        if icir > 0.05 and val_path.exists():
            scored.append((fid, icir, r.get("mean_ic", 0)))
    scored.sort(key=lambda x: x[1], reverse=True)

    result = {}
    for fid, icir, mean_ic in scored[:n]:
        try:
            df = pd.read_parquet(ZOO_DIR / f"{fid}.parquet")
            # 如果 mean_ic < 0, 翻转因子方向
            if mean_ic < 0:
                df = -df
            result[fid] = df
            print(f"  加载因子: {fid} (ICIR={icir:.3f}, IC={mean_ic:+.4f})")
        except Exception as e:
            print(f"  跳过 {fid}: {e}")
    return result


def load_bench_nav() -> Optional[pd.Series]:
    """加载 CSI300 基准净值."""
    csv_path = PROJECT_ROOT / "data" / "bench_nav_sh000300.csv"
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    return df["bench_nav"]


# =====================================================================
# 2. 通用回测引擎
# =====================================================================

FREQ_MAP = {"D": 1, "W": 5, "BW": 10, "M": 21}


def run_backtest(
    signal: pd.DataFrame,
    ret_df: pd.DataFrame,
    topk: int = 30,
    rebal_freq: str = "M",
    kelly: float = 1.0,
    cost_rate: float = BACKTEST_COST_RATE,
    max_turnover: float = 1.0,
    start_date: str = BACKTEST_START,
    end_date: str = BACKTEST_END,
) -> Tuple[pd.Series, dict]:
    """
    通用策略回测.

    Parameters
    ----------
    signal : DataFrame(date × stock), 分数越高越好
    ret_df : DataFrame(date × stock), 日收益率
    topk : 持仓数
    rebal_freq : 'D'=日 / 'W'=周 / 'BW'=双周 / 'M'=月
    kelly : Kelly 系数
    cost_rate : 单边交易成本
    max_turnover : 单次换仓最大换手比例 (0~1)
    """
    freq_days = FREQ_MAP.get(rebal_freq, 21)

    # ── 自动检测信号的有效日期范围，避免无信号期间空跑 ──
    sig_start = signal.index.min()
    sig_end = signal.index.max()
    eff_start = max(pd.Timestamp(start_date), sig_start)
    eff_end = min(pd.Timestamp(end_date), sig_end)

    dates = sorted(d for d in ret_df.index if eff_start <= d <= eff_end)
    if not dates:
        return pd.Series(dtype=float), {}

    nav = 1.0
    nav_list = []
    daily_rets = []
    portfolio = set()
    days_since_rebal = freq_days  # 触发首次换仓
    n_trades = 0
    total_turnover = 0.0

    for date in dates:
        # ── 是否换仓 ──
        if days_since_rebal >= freq_days:
            # 获取当日信号
            if date in signal.index:
                scores = signal.loc[date].dropna().sort_values(ascending=False)
            else:
                # 找最近的有信号日
                avail = signal.index[signal.index <= date]
                if len(avail) > 0:
                    scores = signal.loc[avail[-1]].dropna().sort_values(ascending=False)
                else:
                    scores = pd.Series(dtype=float)

            if len(scores) >= topk:
                target = set(scores.head(topk).index)

                # 换手限制: 逐步过渡
                if max_turnover < 1.0 and portfolio:
                    keep_n = max(int(topk * (1 - max_turnover)), 1)
                    # 保留当前持仓中排名靠前的
                    in_port = scores.reindex(list(portfolio)).dropna()
                    keepers = set(in_port.nlargest(keep_n).index)
                    # 新股从 target 中补齐
                    slots = topk - len(keepers)
                    new_picks = [s for s in scores.index if s not in keepers][:slots]
                    target = keepers | set(new_picks)

                # 计算换手率并扣费
                if portfolio:
                    changed = len(target.symmetric_difference(portfolio))
                    turnover = changed / (2 * max(len(target), 1))
                else:
                    turnover = 1.0  # 首次建仓

                nav *= (1 - turnover * cost_rate * 2)  # 双向成本
                total_turnover += turnover
                n_trades += 1
                portfolio = target
                days_since_rebal = 0

        days_since_rebal += 1

        # ── 当日收益 ──
        if portfolio and date in ret_df.index:
            r = ret_df.loc[date].reindex(list(portfolio)).dropna()
            if len(r) > 0:
                dr = r.mean() * kelly
                nav *= (1 + dr)
                daily_rets.append(dr)
            else:
                daily_rets.append(0.0)
        else:
            daily_rets.append(0.0)

        nav_list.append((date, nav))

    # ── 计算指标 ──
    nav_s = pd.Series(dict(nav_list), name="nav")
    a = np.array(daily_rets)
    n_yr = max(len(dates) / 252, 0.01)

    total_ret = float(nav - 1)
    ann_ret_geo = float(nav ** (1 / n_yr) - 1)                          # CAGR (展示用)
    ann_ret_arith = float(np.mean(a) * 252) if len(a) > 1 else 0        # 算术年化 (Sharpe 用)
    ann_vol = float(np.std(a, ddof=1) * np.sqrt(252)) if len(a) > 1 else 0  # 样本标准差
    sharpe = ann_ret_arith / (ann_vol + 1e-10)                           # 分子分母统一算术框架
    max_dd = float(((nav_s - nav_s.cummax()) / (nav_s.cummax() + 1e-10)).min())
    avg_to = total_turnover / max(n_trades, 1)
    calmar = ann_ret_geo / (abs(max_dd) + 1e-10)                        # Calmar 仍用 CAGR

    metrics = {
        "total_return": round(total_ret, 4),
        "annualized_return": round(ann_ret_geo, 4),
        "volatility": round(ann_vol, 4),
        "sharpe": round(sharpe, 3),
        "max_drawdown": round(max_dd, 4),
        "calmar": round(calmar, 3),
        "avg_turnover": round(avg_to, 3),
        "n_rebalances": n_trades,
        "n_days": len(dates),
        "eff_start": str(dates[0].date()),
        "eff_end": str(dates[-1].date()),
    }
    return nav_s, metrics


# =====================================================================
# 3. 策略配置生成
# =====================================================================

def generate_configs(quick: bool = False) -> List[dict]:
    """生成策略配置列表."""
    configs = []

    if quick:
        # 快速模式: 仅核心组合
        grid = [
            {"rebal": "M", "topk": 30, "kelly": 1.0, "max_to": 1.0},
            {"rebal": "W", "topk": 30, "kelly": 1.0, "max_to": 1.0},
            {"rebal": "D", "topk": 30, "kelly": 1.0, "max_to": 1.0},
            {"rebal": "M", "topk": 30, "kelly": 0.5, "max_to": 1.0},
            {"rebal": "D", "topk": 30, "kelly": 1.0, "max_to": 0.3},
        ]
    else:
        # 完整模式: 广泛搜索
        grid = []
        for rebal in ["D", "W", "BW", "M"]:
            for topk in [20, 30, 50]:
                grid.append({"rebal": rebal, "topk": topk, "kelly": 1.0, "max_to": 1.0})
        # 额外: Kelly 0.5 变体
        for rebal in ["W", "M"]:
            grid.append({"rebal": rebal, "topk": 30, "kelly": 0.5, "max_to": 1.0})
        # 额外: 换手限制变体
        for rebal in ["D", "W"]:
            grid.append({"rebal": rebal, "topk": 30, "kelly": 1.0, "max_to": 0.3})

    # Mega-Alpha 信号
    for g in grid:
        freq_label = {"D": "Daily", "W": "Weekly", "BW": "Biweekly", "M": "Monthly"}[g["rebal"]]
        to_label = "" if g["max_to"] >= 1.0 else f" TO≤{g['max_to']:.0%}"
        kelly_label = "" if g["kelly"] >= 1.0 else f" K{g['kelly']}"
        configs.append({
            "signal": "mega_alpha",
            "rebal_freq": g["rebal"],
            "topk": g["topk"],
            "kelly": g["kelly"],
            "max_turnover": g["max_to"],
            "label": f"MegaAlpha {freq_label} Top{g['topk']}{kelly_label}{to_label}",
        })

    # 单因子信号 (月频 Top30, Kelly 1.0)
    configs.append({
        "signal": "__top_factors__",
        "rebal_freq": "M",
        "topk": 30,
        "kelly": 1.0,
        "max_turnover": 1.0,
        "label": "__placeholder__",  # 运行时替换
    })

    return configs


# =====================================================================
# 4. 主流程
# =====================================================================

def main():
    ap = argparse.ArgumentParser(description="多策略回测")
    ap.add_argument("--quick", action="store_true", help="仅测试核心组合")
    args = ap.parse_args()

    print("=" * 60)
    print("AlphaFactory — Strategy Lab (多策略回测)")
    print("=" * 60)

    # ── 初始化 ──
    t0 = time.time()
    init_qlib()

    print("\n[1/4] 加载数据...")
    ret_df = load_returns()
    print(f"  收益率: {ret_df.shape}")

    mega = load_mega_alpha()
    print(f"  Mega-Alpha: {mega.shape}")

    print("\n  加载 Top 单因子...")
    top_factors = load_top_factors(n=5)
    print(f"  共加载 {len(top_factors)} 个单因子")

    bench_nav = load_bench_nav()
    if bench_nav is not None:
        print(f"  基准 NAV: {len(bench_nav)} 天")

    # ── 生成策略 ──
    configs = generate_configs(quick=args.quick)
    print(f"\n[2/4] 生成 {len(configs)} 个策略配置...")

    # ── 展开单因子配置 ──
    expanded = []
    for c in configs:
        if c["signal"] == "__top_factors__":
            for fid in top_factors:
                short_id = fid.split("_")[-1][:8] if "_" in fid else fid[:8]
                expanded.append({
                    **c,
                    "signal": f"factor_{fid}",
                    "label": f"Factor {short_id} Monthly Top30",
                })
        else:
            expanded.append(c)
    configs = expanded
    print(f"  展开后: {len(configs)} 个策略")

    # ── 运行回测 ──
    print(f"\n[3/4] 运行回测...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 统一比较起点: 以 mega_alpha 的首日为准, 保证所有策略在同一时间窗口内公平对比
    common_start = str(mega.index.min().date())
    common_end = str(mega.index.max().date())
    print(f"  公平比较区间: {common_start} ~ {common_end}")

    all_results = {}
    all_navs = {}

    for i, c in enumerate(configs):
        label = c["label"]

        # 选择信号
        if c["signal"] == "mega_alpha":
            sig = mega
        elif c["signal"].startswith("factor_"):
            fid = c["signal"][7:]
            sig = top_factors.get(fid)
            if sig is None:
                continue
        else:
            continue

        # 运行 (统一使用 common_start/end)
        nav_s, metrics = run_backtest(
            signal=sig,
            ret_df=ret_df,
            topk=c["topk"],
            rebal_freq=c["rebal_freq"],
            kelly=c["kelly"],
            max_turnover=c["max_turnover"],
            start_date=common_start,
            end_date=common_end,
        )

        # 存储结果
        metrics["signal"] = c["signal"]
        metrics["rebal_freq"] = c["rebal_freq"]
        metrics["topk"] = c["topk"]
        metrics["kelly"] = c["kelly"]
        metrics["max_turnover"] = c["max_turnover"]
        all_results[label] = metrics
        all_navs[label] = nav_s

        # 保存 NAV
        safe_name = label.lower().replace(" ", "_").replace("≤", "le").replace("%", "pct")
        nav_s.to_frame("nav").to_parquet(RESULTS_DIR / f"nav_{safe_name}.parquet")

        sr = metrics["sharpe"]
        ann = metrics["annualized_return"]
        dd = metrics["max_drawdown"]
        print(f"  [{i+1}/{len(configs)}] {label:45s}  "
              f"Ann={ann:+7.2%}  Sharpe={sr:6.3f}  DD={dd:7.2%}")

    # ── 保存汇总 ──
    print(f"\n[4/4] 保存结果...")

    # 排行榜 JSON
    summary = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "n_strategies": len(all_results),
        "backtest_period": f"{common_start} ~ {common_end}",
        "cost_rate": BACKTEST_COST_RATE,
        "results": all_results,
    }
    out_path = RESULTS_DIR / "strategy_lab_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"  → {out_path}")

    # 基准 NAV (裁剪到策略实际日期范围, 避免拉伸图表 x 轴)
    if bench_nav is not None and all_navs:
        earliest = min(ns.index.min() for ns in all_navs.values() if len(ns) > 0)
        latest = max(ns.index.max() for ns in all_navs.values() if len(ns) > 0)
        clipped = bench_nav[(bench_nav.index >= earliest) & (bench_nav.index <= latest)]
        if len(clipped) > 0:
            # 归一化为起点 1.0
            clipped = clipped / clipped.iloc[0]
        clipped.to_frame("nav").to_parquet(RESULTS_DIR / "bench_nav.parquet")
    elif bench_nav is not None:
        bench_nav.to_frame("nav").to_parquet(RESULTS_DIR / "bench_nav.parquet")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Strategy Lab 完成 ({elapsed:.1f}s)")
    print(f"  {len(all_results)} 个策略已回测")

    # 排行榜 Top 5
    ranked = sorted(all_results.items(), key=lambda x: x[1]["sharpe"], reverse=True)
    print(f"\n  Top 5 by Sharpe:")
    for rank, (label, m) in enumerate(ranked[:5], 1):
        print(f"    {rank}. {label}: Sharpe={m['sharpe']:.3f}  "
              f"Ann={m['annualized_return']:+.2%}  DD={m['max_drawdown']:.2%}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()