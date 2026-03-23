#!/usr/bin/env python3
"""
AlphaFactory — Channel D: RD-Agent 因子迭代器 (LLM + 模板)
============================================================
模式:
    template — 内置模板因子测试 (无需 LLM)
    llm      — 用 LLM 提出新因子假设, 自动验证并入库

支持 API:
    - Kimi (Moonshot): OPENAI_BASE_URL=https://api.moonshot.cn/v1
    - DeepSeek: OPENAI_BASE_URL=https://api.deepseek.com/v1
    - OpenAI: OPENAI_BASE_URL=https://api.openai.com/v1
    自动根据 base_url 推断模型名

用法:
    python scripts/mining/channel_d_rdagent.py --mode template
    python scripts/mining/channel_d_rdagent.py --mode llm --max-iter 10
"""
import argparse
import json
import os
import re
import sys
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

from config.settings import PROJECT_ROOT as _PR, ZOO_DIR, LOGS_DIR, QLIB_URI, load_env

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("channel_d")

RDAGENT_LOG_DIR = LOGS_DIR / "rdagent"
RDAGENT_LOG_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================================
# LLM 客户端: 自动适配 Kimi / DeepSeek / OpenAI
# =========================================================================

def _auto_detect_model(base_url: str, env_model: str = "") -> str:
    """根据 base_url 自动推断合适的模型名."""
    """
    详细解释函数：根据提供的 base_url 自动识别并返回相应的 LLM 模型名称。
    """
    if env_model and env_model != "gpt-4o-mini":
        # 用户显式指定了非默认模型, 尊重用户选择
        return env_model

    url_lower = base_url.lower()
    if "moonshot" in url_lower or "kimi" in url_lower:
        return "moonshot-v1-8k"
    elif "deepseek" in url_lower:
        return "deepseek-chat"
    elif "openai" in url_lower:
        return "gpt-4o-mini"
    elif "anthropic" in url_lower:
        return "claude-3-haiku-20240307"
    elif "dashscope" in url_lower or "aliyun" in url_lower:
        return "qwen-turbo"
    elif "zhipu" in url_lower:
        return "glm-4-flash"
    else:
        # 未知 API, 尝试用 env_model 或通用默认
        return env_model if env_model else "gpt-4o-mini"


def create_llm_client():
    """
    创建 LLM 客户端, 自动从 .env 读取配置.
    支持 Kimi(Moonshot), DeepSeek, OpenAI 等 OpenAI 兼容 API.
    """
    env = load_env()

    api_key = (env.get("OPENAI_API_KEY") or
               env.get("MOONSHOT_API_KEY") or
               env.get("KIMI_API_KEY") or
               env.get("DEEPSEEK_API_KEY") or
               env.get("ANTHROPIC_API_KEY"))
    base_url = (env.get("OPENAI_BASE_URL") or
                env.get("LLM_BASE_URL") or
                "https://api.openai.com/v1")
    env_model = env.get("LLM_MODEL", env.get("OPENAI_MODEL", ""))

    if not api_key:
        print("ERROR: 未配置 API Key.")
        print("请在 .env 中设置 OPENAI_API_KEY (兼容 Kimi/DeepSeek/OpenAI)")
        return None, None

    model = _auto_detect_model(base_url, env_model)
    print(f"  LLM 配置: base_url={base_url}")
    print(f"  模型: {model}")

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url=base_url)
        return client, model
    except ImportError:
        print("ERROR: pip install openai")
        return None, None


# =========================================================================
# 内置模板因子
# =========================================================================
TEMPLATE_FACTORS = [
    "Sub(Ref($close,1),$close)",
    "Div(Sub($close,Ref($close,5)),Ref($close,5))",
    "Div(Sub($close,Ref($close,20)),Ref($close,20))",
    "Corr($close,$volume,10)",
    "Corr($close,$volume,20)",
    "Div(Sub($volume,Ref($volume,5)),Ref($volume,5))",
    "Std($close,10)",
    "Std($close,20)",
    "Div(Sub($high,$low),$close)",
    "Div(Sub($close,$low),Sub($high,$low))",
    "Mean(Div(Sub($high,$low),$close),5)",
    "Sub(Div($close,$open),1)",
    "Div(Sum(Greater(Sub($close,Ref($close,1)),0),14),Sum(Abs(Sub($close,Ref($close,1))),14))",
    "Sub(EMA($close,12),EMA($close,26))",
    "Sub(EMA($close,5),EMA($close,20))",
    "Div($volume,Ref($volume,20))",
    "Div(EMA($close,5),EMA($close,60))",
    "Neg(Div(Sub($close,Mean($close,10)),Std($close,10)))",
    "Neg(Corr($close,$volume,5))",
    "Div(Sub($close,$vwap),$vwap)",
    "Mean(Div(Sub($close,$vwap),$vwap),10)",
    "Corr(Rank($close),Rank($volume),20)",
    "Corr($close,Mul($high,$low),10)",
    "Div(Sub($high,Ref($high,1)),Ref($high,1))",
    "Div(Std($close,5),Ref(Std($close,5),5))",
]


# =========================================================================
# IC 计算 (统一后端)
# =========================================================================

def compute_factor_ic(expression: str, **kwargs):
    """自动选择后端计算 IC, 同时返回因子值 DataFrame."""
    try:
        from evaluation.ic_evaluator import load_all_fields, calc_rank_ic_series
        from evaluation.expression_eval import ExpressionEvaluator
    except ImportError:
        logger.error("无法导入 evaluation 模块")
        return None, None, None, None

    try:
        fields, label = load_all_fields()
        evaluator = ExpressionEvaluator(fields)
        factor_df = evaluator.evaluate(expression)
    except Exception as e:
        logger.error(f"表达式计算异常: {expression} | {e}")
        return None, None, None, None


    ic_series = calc_rank_ic_series(factor_df, label)
    if len(ic_series) == 0:
        return None, None, None, None

    test_start = kwargs.get("test_start", "2024-01-01")
    test_end = kwargs.get("test_end", "2025-06-30")
    test_mask = (ic_series.index >= test_start) & (ic_series.index <= test_end)
    test_ic = float(ic_series[test_mask].mean()) if test_mask.sum() > 0 else float(ic_series.mean())
    ic_std = ic_series.std()
    icir = float(ic_series.mean() / ic_std) if ic_std > 0 else 0.0

    return ic_series, test_ic, icir, factor_df


# =========================================================================
# 模板模式
# =========================================================================

def run_template_mode(max_iter: int = None, min_ic: float = 0.01,
                      min_icir: float = 0.05, channel: str = "channel_d"):
    from factor_pool import register_factor, print_pool_summary

    factors = TEMPLATE_FACTORS[:max_iter] if max_iter else TEMPLATE_FACTORS
    print(f"\n模板模式: 评估 {len(factors)} 个内置因子")

    registered = 0
    for i, expr in enumerate(factors, 1):
        print(f"\n[{i}/{len(factors)}] {expr[:60]}")
        ic_series, test_ic, icir, factor_df = compute_factor_ic(expr)
        if ic_series is None:
            print(f"  ❌ 计算失败")
            continue
        print(f"  IC={test_ic:.4f}  ICIR={icir:.3f}")
        if abs(test_ic or 0) < min_ic or abs(icir or 0) < min_icir:
            print(f"  ⏭️ 未通过阈值")
            continue
        fid = register_factor(
            expression=expr, channel=channel,
            values=factor_df,
            ic_series=ic_series if isinstance(ic_series, pd.Series) and len(ic_series) > 1 else None,
            metadata={"test_ic": test_ic, "icir": icir, "source": "rdagent_template"},
        )
        print(f"  ✅ 注册: {fid}")
        registered += 1

    print(f"\n模板模式完成: {registered}/{len(factors)} 通过")
    print_pool_summary()


# =========================================================================
# LLM 模式
# =========================================================================

def run_llm_mode(max_iter: int = 10, min_ic: float = 0.01,
                 min_icir: float = 0.05, factors_per_round: int = 5,
                 channel: str = "channel_d"):
    from factor_pool import register_factor, print_pool_summary

    client, model = create_llm_client()
    if client is None:
        return

    system_prompt = """你是一个量化因子研究员. 提出新的 Alpha 因子表达式.

表达式使用以下函数:
- 字段: $open, $close, $high, $low, $volume, $vwap
- 算术: Add(a,b), Sub(a,b), Mul(a,b), Div(a,b), Neg(a), Abs(a), Log(a), Sign(a)
- 时序: Ref(x,n), Mean(x,n), Sum(x,n), Std(x,n), EMA(x,n), WMA(x,n), Delta(x,n), Min(x,n), Max(x,n)
- 排名: Rank(x), CSRank(x)
- 比较: Greater(a,b), Less(a,b)
- 双序列: Corr(a,b,n), Cov(a,b,n)


请一次提出 {n} 个因子, 用 JSON 格式返回:
[{{"expression": "...", "hypothesis": "..."}}]

要求:
1. 每个因子有明确的金融逻辑
2. 组合多个信号 (动量+波动, 量价背离等)
3. 表达式必须可解析
注意:
1. 严禁使用 +, -, *, / 等中缀运算符.
   例如不要写 $close - Ref($close, 1),
   必须写 Sub($close, Ref($close, 1)).
2. 整个表达式必须是单个函数树, 例如:
   - 合法: Div(Sub(Mean($close, 60), Mean($close, 20)), Mean($close, 20))
   - 不合法: Sub(Mean($close, 60), Mean($close, 20)) / Mean($close, 20)
"""

    all_log = []
    registered = 0

    for iteration in range(1, max_iter + 1):
        print(f"\n{'='*60}")
        print(f"LLM 迭代 {iteration}/{max_iter}")
        print(f"{'='*60}")

        user_msg = f"请提出 {factors_per_round} 个新的 Alpha 因子."
        if all_log:
            recent = all_log[-5:]
            feedback = "\n".join([
                f"  {r['expression'][:50]}: IC={r.get('test_ic', 'N/A')}"
                for r in recent
            ])
            user_msg += f"\n\n上轮反馈:\n{feedback}\n请改进."

        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt.format(n=factors_per_round)},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.8,
            )
            text = resp.choices[0].message.content

            json_match = re.search(r'\[.*\]', text, re.DOTALL)
            if not json_match:
                print(f"  ❌ 返回无法解析")
                continue
            proposals = json.loads(json_match.group())

        except Exception as e:
            print(f"  ❌ LLM 调用失败: {e}")
            # 自动诊断
            if "404" in str(e) or "model" in str(e).lower():
                print(f"  提示: 模型 '{model}' 可能不被当前 API 支持")
                print(f"  请在 .env 中设置 LLM_MODEL 为正确的模型名")
            time.sleep(5)
            continue

        for prop in proposals:
            expr = prop.get("expression", "")
            hypo = prop.get("hypothesis", "")
            print(f"\n  评估: {expr[:55]}")
            print(f"  假设: {hypo}")

            ic_series, test_ic, icir, factor_df = compute_factor_ic(expr)
            all_log.append({"expression": expr, "hypothesis": hypo,
                            "test_ic": test_ic, "icir": icir, "iteration": iteration})

            if ic_series is None:
                print(f"    ❌ 计算失败")
                continue
            print(f"    IC={test_ic:.4f}  ICIR={icir:.3f}")
            if abs(test_ic or 0) < min_ic or abs(icir or 0) < min_icir:
                print(f"    ⏭️ 未达阈值")
                continue

            fid = register_factor(
                expression=expr, channel=channel,
                values=factor_df,
                ic_series=ic_series if isinstance(ic_series, pd.Series) and len(ic_series) > 1 else None,
                metadata={"test_ic": test_ic, "icir": icir, "hypothesis": hypo,
                          "source": "rdagent_llm", "iteration": iteration},
            )
            print(f"    ✅ 注册: {fid}")
            registered += 1

        time.sleep(2)

    # 保存日志
    log_path = RDAGENT_LOG_DIR / f"llm_log_{datetime.now():%Y%m%d_%H%M%S}.json"
    log_path.write_text(json.dumps(all_log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nLLM 模式完成: {registered} 个因子通过 ({max_iter} 轮)")
    print_pool_summary()


# =========================================================================
# CLI
# =========================================================================

def main():
    ap = argparse.ArgumentParser(description="Channel D: RD-Agent 因子迭代器")
    ap.add_argument("--mode", choices=["template", "llm"], default="template")
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--min-ic", type=float, default=0.01)
    ap.add_argument("--min-icir", type=float, default=0.05)
    ap.add_argument("--factors-per-round", type=int, default=5)
    ap.add_argument("--channel", default="channel_d")
    args = ap.parse_args()

    print(f"\n{'='*60}")
    print(f"AlphaFactory Channel D: RD-Agent ({args.mode} 模式)")
    print(f"{'='*60}")

    if args.mode == "template":
        run_template_mode(max_iter=args.max_iter, min_ic=args.min_ic,
                          min_icir=args.min_icir, channel=args.channel)
    elif args.mode == "llm":
        run_llm_mode(max_iter=args.max_iter, min_ic=args.min_ic,
                     min_icir=args.min_icir,
                     factors_per_round=args.factors_per_round,
                     channel=args.channel)


if __name__ == "__main__":
    main()
