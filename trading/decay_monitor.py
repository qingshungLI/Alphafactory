#!/usr/bin/env python3
"""
AlphaFactory — Alpha 衰减监控
===============================
监控滚动 Sharpe，衰减时自动触发 RD-Agent 重挖因子。

用法:
    python trading/decay_monitor.py              # 单次检测
    python trading/decay_monitor.py --watch      # 持续监控（每24h）
    python trading/decay_monitor.py --no-trigger # 只检测不触发
"""
import json, time, argparse, subprocess, sys
import numpy as np, pandas as pd
from datetime import datetime
from config.settings import (
    PROJECT_ROOT, VALIDATED_DIR, LOGS_DIR,
    DECAY_WINDOW, DECAY_THRESHOLD, DECAY_COOLDOWN,
)


def load_nav(config="half_kelly_top50"):
    p = VALIDATED_DIR / f"sim_nav_{config}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"NAV not found: {p}")
    return pd.read_parquet(p)["nav"]


def compute_rolling_sharpe(nav_s, window=DECAY_WINDOW):
    rets = nav_s.pct_change().dropna()
    return (rets.rolling(window).mean() / (rets.rolling(window).std()+1e-10)) * np.sqrt(252)


def detect_decay(roll_sr, threshold=DECAY_THRESHOLD):
    events, in_decay = [], False
    for date, sr in roll_sr.items():
        if pd.isna(sr): continue
        if sr < threshold and not in_decay:
            events.append({"date":str(date)[:10], "rolling_sharpe":round(float(sr),3),
                           "threshold":threshold})
            in_decay = True
        elif sr >= threshold:
            in_decay = False
    return events


def _trigger_log_path():
    return VALIDATED_DIR / "decay_trigger_log.json"

def should_trigger(cooldown=DECAY_COOLDOWN):
    p = _trigger_log_path()
    if not p.exists(): return True
    log = json.load(open(p))
    if not log: return True
    last = datetime.fromisoformat(log[-1]["triggered_at"])
    return (datetime.now() - last).days >= cooldown


def trigger_rdagent():
    print("[DECAY] Triggering RD-Agent...")
    cmd = [sys.executable, str(PROJECT_ROOT/"scripts/rdagent_runner.py"),
           "--mode","llm","--max-iter","5","--factors-per-round","5"]
    log_path = LOGS_DIR / f"rdagent_decay_{datetime.now():%Y%m%d_%H%M}.log"
    try:
        with open(log_path,"w") as f:
            proc = subprocess.Popen(cmd, stdout=f, stderr=f, cwd=str(PROJECT_ROOT))
        print(f"[DECAY] PID={proc.pid} log={log_path}")
        # 记录
        p = _trigger_log_path()
        log = json.load(open(p)) if p.exists() else []
        log.append({"triggered_at":datetime.now().isoformat(), "pid":proc.pid})
        json.dump(log, open(p,"w"), indent=2)
    except Exception as e:
        print(f"[DECAY] Failed: {e}")


def run_once(window=DECAY_WINDOW, threshold=DECAY_THRESHOLD,
             cooldown=DECAY_COOLDOWN, auto_trigger=True, nav_config="half_kelly_top50"):
    print(f"Decay Monitor | window={window}d threshold={threshold} cooldown={cooldown}d")
    try:
        nav_s = load_nav(nav_config)
    except FileNotFoundError as e:
        print(f"ERROR: {e}"); return
    roll_sr = compute_rolling_sharpe(nav_s, window)
    current = float(roll_sr.dropna().iloc[-1]) if len(roll_sr.dropna())>0 else None
    events = detect_decay(roll_sr, threshold)
    status = "DECAY" if current and current < threshold else "HEALTHY"
    print(f"Current Sharpe({window}d): {current:.3f}  Status: {status}  Events: {len(events)}")
    json.dump(events, open(VALIDATED_DIR/"decay_events.json","w"), indent=2)
    if auto_trigger and current is not None and current < threshold and should_trigger(cooldown):
        trigger_rdagent()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--window", type=int, default=DECAY_WINDOW)
    ap.add_argument("--threshold", type=float, default=DECAY_THRESHOLD)
    ap.add_argument("--cooldown", type=int, default=DECAY_COOLDOWN)
    ap.add_argument("--no-trigger", action="store_true")
    ap.add_argument("--nav", default="half_kelly_top50")
    args = ap.parse_args()
    if args.watch:
        while True:
            try: run_once(args.window, args.threshold, args.cooldown, not args.no_trigger, args.nav)
            except Exception as e: print(f"ERROR: {e}")
            print("Sleeping 24h..."); time.sleep(86400)
    else:
        run_once(args.window, args.threshold, args.cooldown, not args.no_trigger, args.nav)

if __name__ == "__main__":
    main()
