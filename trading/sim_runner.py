#!/usr/bin/env python3
"""
AlphaFactory Stage 7 — 模拟交易运行器
======================================
读取 Mega-Alpha pred.pkl → 月末再平衡 → Kelly 仓位 → 三种配置对比

用法:
    cd /dev/shm/alphafactory && python3 trading/sim_runner.py
"""
import json, numpy as np, pandas as pd
from config.settings import VALIDATED_DIR, QLIB_URI, BACKTEST_START, BACKTEST_END


def load_signals():
    p = VALIDATED_DIR / "pred.pkl"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run run_pipeline.py first.")
    return pd.read_pickle(p)


def load_returns(start=BACKTEST_START, end=BACKTEST_END):
    import qlib; from qlib.data import D
    try: qlib.init(provider_uri=str(QLIB_URI), region="cn")
    except Exception: pass
    df = D.features(D.instruments("all"), ["$close","Ref($close,-1)"],
                    start_time=start, end_time=end, freq="day")
    df.columns = ["close","fwd"]; df["ret"] = df["fwd"]/df["close"]-1
    return df["ret"].unstack(level="instrument")


def run_simulation(pred, ret_df, top_n=30, cost_rate=0.0015,
                   start_date=BACKTEST_START, end_date=BACKTEST_END, kelly=0.5):
    dates = [d for d in sorted(ret_df.index)
             if pd.Timestamp(start_date) <= d <= pd.Timestamp(end_date)]
    nav, nav_list, daily_rets, trade_log = 1.0, [], [], []
    portfolio, last_mo = set(), None
    for date in dates:
        mo = (date.year, date.month)
        if mo != last_mo:
            try:
                if "datetime" in pred.index.names:
                    avail = pred.index.get_level_values("datetime").unique()
                    avail = avail[avail <= date]
                    scores = pred.xs(avail[-1], level="datetime") if len(avail)>0 else None
                else:
                    scores = pred.loc[date] if date in pred.index else None
                new_port = set(scores.nlargest(top_n).index) if scores is not None else portfolio
            except Exception: new_port = portfolio
            to = len(new_port.symmetric_difference(portfolio)) / (2*max(len(new_port),1))
            nav *= (1 - to * cost_rate)
            trade_log.append({"date":str(date)[:10],"turnover":round(to,3)})
            portfolio, last_mo = new_port, mo
        if not portfolio or date not in ret_df.index:
            nav_list.append((date,nav)); continue
        r = ret_df.loc[date].reindex(list(portfolio)).dropna()
        if len(r)>0:
            dr = r.mean() * kelly; nav *= (1+dr); daily_rets.append(dr)
        nav_list.append((date,nav))
    nav_s = pd.Series(dict(nav_list), name="nav")
    a = np.array(daily_rets); n_yr = len(dates)/252
    ann_r = float(nav**(1/max(n_yr,.01))-1)
    ann_v = float(a.std()*np.sqrt(252)) if len(a)>0 else 0
    max_dd = float(((nav_s - nav_s.cummax())/(nav_s.cummax()+1e-10)).min())
    return nav_s, {
        "total_return":round(float(nav-1),4), "annualized_return":round(ann_r,4),
        "volatility":round(ann_v,4), "sharpe":round(ann_r/(ann_v+1e-10),4),
        "max_drawdown":round(max_dd,4), "avg_turnover":round(np.mean([t["turnover"] for t in trade_log]),3),
        "kelly":kelly, "top_n":top_n,
    }, trade_log


def detect_decay(nav_s, window=60, threshold=0.15):
    rets = nav_s.pct_change().dropna()
    roll_sr = (rets.rolling(window).mean()/(rets.rolling(window).std()+1e-10))*np.sqrt(252)
    events, in_decay = [], False
    for date, sr in roll_sr.items():
        if pd.isna(sr): continue
        if sr < threshold and not in_decay:
            events.append({"date":str(date)[:10],"rolling_sharpe":round(float(sr),3)})
            in_decay = True
        elif sr >= threshold: in_decay = False
    return events


def main():
    print("="*50+"\nAlphaFactory Stage 7\n"+"="*50)
    pred, ret_df = load_signals(), load_returns()
    configs = [
        {"top_n":30,"kelly":1.0,"label":"Full Kelly Top30"},
        {"top_n":30,"kelly":0.5,"label":"Half Kelly Top30"},
        {"top_n":50,"kelly":0.5,"label":"Half Kelly Top50"},
    ]
    results = {}
    for c in configs:
        nav_s, m, _ = run_simulation(pred, ret_df, top_n=c["top_n"], kelly=c["kelly"])
        results[c["label"]] = m
        print(f"\n[{c['label']}] Ann={m['annualized_return']:+.2%} Sharpe={m['sharpe']:.3f} DD={m['max_drawdown']:.2%}")
        safe = c["label"].replace(" ","_").lower()
        nav_s.to_frame("nav").to_parquet(VALIDATED_DIR / f"sim_nav_{safe}.parquet")
    json.dump(results, open(VALIDATED_DIR/"stage7_sim_summary.json","w"), indent=2)
    json.dump(detect_decay(nav_s), open(VALIDATED_DIR/"decay_events.json","w"), indent=2)

if __name__ == "__main__":
    main()
