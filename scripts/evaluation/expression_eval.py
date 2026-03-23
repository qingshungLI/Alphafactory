#!/usr/bin/env python3
"""
AlphaFactory — 统一因子表达式求值引擎
======================================
合并原 evaluate_all_factors.py / evaluate_channel_d.py 中重复的
AlphaGenEvaluator / ChannelDEvaluator 为单一 ExpressionEvaluator 类.

支持全部 Channel B/D 风格的嵌套函数表达式:
  算术: Add, Sub, Mul, Div, Neg
  一元: Abs, Log, Sign, Sqrt
  比较: Greater, Less
  时序: Ref, Mean, Sum, Std, Var, Med, Mad, Min, Max, Delta, WMA, EMA
  双序列: Cov, Corr
  排名: Rank, CSRank

用法:
    from scripts.evaluation.expression_eval import ExpressionEvaluator
    evaluator = ExpressionEvaluator(fields)
    df = evaluator.evaluate("Div(Sub($close,Ref($close,20)),Ref($close,20))")
"""
import re
import numpy as np
import pandas as pd
from typing import Dict, Union

Numeric = Union[int, float]
FrameOrScalar = Union[pd.DataFrame, Numeric]


class ExpressionEvaluator:
    """
    在 Qlib-style DataFrame dict 上求值嵌套函数表达式.

    Parameters
    ----------
    fields : dict
        {"$close": DataFrame, "$open": DataFrame, ...}
        每个 DataFrame 的 index=datetime, columns=stock.
    """

    def __init__(self, fields: Dict[str, pd.DataFrame]):
        self.fields = fields
        self._ref_shape: pd.DataFrame = next(iter(fields.values()))
        self._cache: Dict[str, FrameOrScalar] = {}

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def evaluate(self, expr: str) -> pd.DataFrame:
        """求值表达式, 返回 DataFrame (index=date, columns=stock)."""
        self._cache = {}
        try:
            result = self._eval(expr.strip())
            return self._to_df(result)
        except Exception as e:
            raise ValueError(f"表达式求值失败: {expr} → {e}") from e

    # ------------------------------------------------------------------
    # recursive parser
    # ------------------------------------------------------------------
    def _eval(self, expr: str) -> FrameOrScalar:
        expr = expr.strip()
        if expr in self._cache:
            return self._cache[expr]
        result = self._eval_inner(expr)
        self._cache[expr] = result
        return result

    def _eval_inner(self, expr: str) -> FrameOrScalar:
        # 1. 字段引用
        if expr.startswith("$"):
            if expr in self.fields:
                return self.fields[expr].copy()
            raise ValueError(f"未知字段: {expr}")

        # 2. 数值常量
        try:
            return float(expr)
        except ValueError:
            pass

        # 3. 函数调用
        m = re.match(r'^([A-Za-z_]+)\((.+)\)$', expr, re.DOTALL)
        if not m:
            raise ValueError(f"无法解析: {expr}")

        func_name = m.group(1)
        args = self._split_args(m.group(2))
        return self._dispatch(func_name, args)

    # ------------------------------------------------------------------
    # arg splitting
    # ------------------------------------------------------------------
    @staticmethod
    def _split_args(s: str) -> list:
        args, depth, cur = [], 0, []
        for c in s:
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
            elif c == ',' and depth == 0:
                args.append(''.join(cur).strip())
                cur = []
                continue
            cur.append(c)
        if cur:
            args.append(''.join(cur).strip())
        return args

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _parse_window(self, s: str) -> int:
        s = s.strip()
        return int(s[:-1]) if s.endswith('d') else int(s)

    def _to_df(self, val: FrameOrScalar) -> pd.DataFrame:
        if isinstance(val, (int, float)):
            return pd.DataFrame(val, index=self._ref_shape.index,
                                columns=self._ref_shape.columns)
        return val

    # ------------------------------------------------------------------
    # operator dispatch
    # ------------------------------------------------------------------
    def _dispatch(self, func: str, args: list) -> FrameOrScalar:
        # ── 算术 ──────────────────────────────────────────────
        if func == "Add":
            return self._to_df(self._eval(args[0])) + self._to_df(self._eval(args[1]))
        if func == "Sub":
            return self._to_df(self._eval(args[0])) - self._to_df(self._eval(args[1]))
        if func == "Mul":
            return self._to_df(self._eval(args[0])) * self._to_df(self._eval(args[1]))
        if func == "Div":
            b = self._to_df(self._eval(args[1]))
            return self._to_df(self._eval(args[0])) / b.replace(0, np.nan)
        if func == "Neg":
            return -self._to_df(self._eval(args[0]))

        # ── 一元 ──────────────────────────────────────────────
        if func == "Abs":
            return self._to_df(self._eval(args[0])).abs()
        if func == "Log":
            return np.log(self._to_df(self._eval(args[0])).clip(lower=1e-10))
        if func == "Sign":
            return np.sign(self._to_df(self._eval(args[0])))
        if func == "Sqrt":
            return np.sqrt(self._to_df(self._eval(args[0])).clip(lower=0))

        # ── 排名 ──────────────────────────────────────────────
        if func in ("Rank", "CSRank", "cs_rank"):
            x = self._to_df(self._eval(args[0]))
            return x.rank(axis=1, pct=True)

        # ── 比较 (返回 max/min 语义) ─────────────────────────
        if func == "Greater":
            a = self._to_df(self._eval(args[0]))
            b = self._to_df(self._eval(args[1]))
            return np.maximum(a, b)
        if func == "Less":
            a = self._to_df(self._eval(args[0]))
            b = self._to_df(self._eval(args[1]))
            return np.minimum(a, b)

        # ── 布尔比较 ─────────────────────────────────────────
        if func == "Gt":
            return (self._to_df(self._eval(args[0])) > self._to_df(self._eval(args[1]))).astype(float)
        if func == "Lt":
            return (self._to_df(self._eval(args[0])) < self._to_df(self._eval(args[1]))).astype(float)

        # ── 条件 ──────────────────────────────────────────────
        if func == "If":
            cond = self._to_df(self._eval(args[0]))
            a = self._to_df(self._eval(args[1]))
            b = self._to_df(self._eval(args[2]))
            return a.where(cond > 0, b)

        # ── 时间序列 (窗口) ──────────────────────────────────
        w = self._parse_window(args[-1]) if len(args) >= 2 else 1

        if func == "Ref":
            return self._to_df(self._eval(args[0])).shift(w)
        if func == "Mean":
            return self._to_df(self._eval(args[0])).rolling(w, min_periods=1).mean()
        if func == "Sum":
            return self._to_df(self._eval(args[0])).rolling(w, min_periods=1).sum()
        if func == "Std":
            return self._to_df(self._eval(args[0])).rolling(w, min_periods=1).std()
        if func == "Var":
            return self._to_df(self._eval(args[0])).rolling(w, min_periods=1).var()
        if func == "Med":
            return self._to_df(self._eval(args[0])).rolling(w, min_periods=1).median()
        if func == "Mad":
            x = self._to_df(self._eval(args[0]))
            return x.rolling(w, min_periods=1).apply(
                lambda s: np.median(np.abs(s - np.median(s))), raw=True)
        if func == "Min":
            return self._to_df(self._eval(args[0])).rolling(w, min_periods=1).min()
        if func == "Max":
            return self._to_df(self._eval(args[0])).rolling(w, min_periods=1).max()
        if func == "Delta":
            return self._to_df(self._eval(args[0])).diff(w)

        # ── 加权/指数移动 ────────────────────────────────────
        if func == "WMA":
            x = self._to_df(self._eval(args[0]))
            weights = np.arange(1, w + 1, dtype=float)
            return x.rolling(w, min_periods=1).apply(
                lambda s: np.average(s[-len(weights):], weights=weights[:len(s)]),
                raw=True)
        if func == "EMA":
            return self._to_df(self._eval(args[0])).ewm(span=w, adjust=False).mean()

        # ── 双序列窗口 ──────────────────────────────────────
        if func in ("Cov", "Corr"):
            a = self._to_df(self._eval(args[0]))
            b = self._to_df(self._eval(args[1]))
            w2 = self._parse_window(args[2])
            if func == "Cov":
                return a.rolling(w2, min_periods=2).cov(b)
            else:
                return a.rolling(w2, min_periods=2).corr(b)

        # ── 组合运算 (AlphaGen 特有) ─────────────────────────
        if func == "Pow":
            return self._to_df(self._eval(args[0])) ** self._to_df(self._eval(args[1]))
        if func == "Max2":
            return np.maximum(self._to_df(self._eval(args[0])),
                              self._to_df(self._eval(args[1])))
        if func == "Min2":
            return np.minimum(self._to_df(self._eval(args[0])),
                              self._to_df(self._eval(args[1])))

        raise ValueError(f"未知函数: {func}")
