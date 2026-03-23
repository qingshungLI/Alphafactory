#!/usr/bin/env python3
"""
AlphaFactory - Layer 2: 因子质量控制与抗衰减模块
=================================================
从 QuantaAlpha 的 FactorRegulator / QualityGate 机制中抽象而来，
不依赖 QuantaAlpha 运行时，可独立用于任意通道产出的因子。

三大防线:
  1. 复杂度约束 (ComplexityGuard)
     - 表达式长度 / AST 节点数 / 自由参数比 / 基础特征数
  2. 语义去重 (SemanticDedup)
     - AST 最大公共子树 / IC 相关性 / 表达式 hash 快速过滤
  3. 统计检验过滤 (StatisticalFilter)
     - 滚动 IC 衰减检测 / 半衰期 / 换手惩罚 / 收益衰减告警

用法:
    from scripts.factor_decay import FactorQualityController
    ctrl = FactorQualityController(factor_zoo_path="factors/zoo/registry.json")
    result = ctrl.evaluate(expression="cs_rank(log(div(low, close)))",
                           ic_series=pd.Series(...))
    print(result)  # {"passed": True, "complexity_ok": True, ...}
"""
import os
import re
# Tip: Use config.settings.ZOO_DIR for default paths
import ast
import json
import hashlib
import logging
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("factor_quality")


# =========================================================================
# AST 解析器 (轻量版, 不依赖 pyparsing)
# =========================================================================
@dataclass
class ASTNode:
    """因子表达式 AST 节点"""
    node_type: str       # "var", "num", "func", "binop", "unary"
    value: str = ""      # 变量名/函数名/运算符/数值
    children: list = field(default_factory=list)

    @property
    def size(self) -> int:
        """子树节点数"""
        return 1 + sum(c.size for c in self.children)

    @property
    def depth(self) -> int:
        """子树深度"""
        if not self.children:
            return 1
        return 1 + max(c.depth for c in self.children)

    def tree_str(self) -> str:
        """规范化字符串表示 (用于 hash 比较)"""
        if self.node_type == "var":
            return self.value
        elif self.node_type == "num":
            return str(round(float(self.value), 6))
        elif self.node_type == "func":
            args = ",".join(c.tree_str() for c in self.children)
            return f"{self.value}({args})"
        elif self.node_type == "binop":
            l_str = self.children[0].tree_str() if self.children else "?"
            r_str = self.children[1].tree_str() if len(self.children) > 1 else "?"
            # 交换律归一化: +, * 的子树按字典序排列
            if self.value in ("+", "*"):
                parts = sorted([l_str, r_str])
                return f"({parts[0]}{self.value}{parts[1]})"
            return f"({l_str}{self.value}{r_str})"
        elif self.node_type == "unary":
            return f"{self.value}({self.children[0].tree_str()})"
        return self.value

    def all_subtrees(self) -> list:
        """收集所有子树"""
        result = [self]
        for c in self.children:
            result.extend(c.all_subtrees())
        return result

    def variables(self) -> set:
        """收集所有变量名"""
        if self.node_type == "var":
            return {self.value}
        result = set()
        for c in self.children:
            result.update(c.variables())
        return result

    def numeric_count(self) -> int:
        """数值常量节点数"""
        count = 1 if self.node_type == "num" else 0
        for c in self.children:
            count += c.numeric_count()
        return count


def parse_expression(expr: str) -> Optional[ASTNode]:
    """
    将因子表达式解析为 AST 树

    支持格式:
      - GP 格式: cs_rank(log(div(low, close)))
      - Qlib 格式: Log($low/$close)
      - 混合: Mul($close, -1)
    """
    expr = expr.strip()
    if not expr:
        return None

    # 数字常量
    try:
        float(expr)
        return ASTNode("num", expr)
    except ValueError:
        pass

    # 变量 (含 $ 前缀)
    if re.match(r'^\$?[a-zA-Z_]\w*$', expr) and '(' not in expr:
        return ASTNode("var", expr.replace("$", ""))

    # 函数调用: func_name(args...)
    m = re.match(r'^(\w+)\((.+)\)$', expr)
    if m:
        fname = m.group(1)
        args_str = m.group(2)

        # 一元函数
        if fname in ("neg", "log", "abs", "sign", "cs_rank", "cs_zscore",
                      "Log", "Abs", "Sign", "Neg", "Ref", "Mean", "Std",
                      "protected_log", "protected_sqrt",
                      "ts_mean", "ts_std", "ts_max", "ts_min", "ts_rank",
                      "ts_delta", "delay"):
            args = _split_toplevel_args(args_str)
            children = [parse_expression(a) for a in args if a.strip()]
            children = [c for c in children if c is not None]
            return ASTNode("func", fname.lower(), children)

        # 二元函数: div(a, b), add(a, b), Mul(a, b), etc.
        if fname in ("div", "add", "sub", "mul", "Div", "Add", "Sub", "Mul",
                      "protected_div", "ts_corr", "Corr", "Cov"):
            args = _split_toplevel_args(args_str)
            children = [parse_expression(a) for a in args if a.strip()]
            children = [c for c in children if c is not None]
            return ASTNode("func", fname.lower(), children)

        # 通用函数
        args = _split_toplevel_args(args_str)
        children = [parse_expression(a) for a in args if a.strip()]
        children = [c for c in children if c is not None]
        return ASTNode("func", fname.lower(), children)

    # 中缀运算: (a)/(b), $low/$close
    # 找最外层运算符 (优先级: +- 然后 */)
    for ops in [("+", "-"), ("*", "/")]:
        idx = _find_toplevel_op(expr, ops)
        if idx >= 0:
            left = parse_expression(expr[:idx].strip().strip("()"))
            right = parse_expression(expr[idx + 1:].strip().strip("()"))
            if left and right:
                return ASTNode("binop", expr[idx], [left, right])

    # 负号
    if expr.startswith("-") or expr.startswith("(-)"):
        inner = parse_expression(expr.lstrip("-").strip("()"))
        if inner:
            return ASTNode("unary", "neg", [inner])

    # 去括号重试
    if expr.startswith("(") and expr.endswith(")"):
        return parse_expression(expr[1:-1])

    # fallback: 当作变量
    return ASTNode("var", expr.replace("$", ""))


def _split_toplevel_args(s: str) -> List[str]:
    """按顶层逗号分割参数"""
    args = []
    depth = 0
    start = 0
    for i, c in enumerate(s):
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif c == ',' and depth == 0:
            args.append(s[start:i].strip())
            start = i + 1
    args.append(s[start:].strip())
    return [a for a in args if a]


def _find_toplevel_op(expr: str, ops: tuple) -> int:
    """从右向左找最外层运算符 (保证正确优先级)"""
    depth = 0
    best = -1
    for i, c in enumerate(expr):
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif depth == 0 and c in ops and i > 0:
            best = i  # 取最右边的 (左结合)
    return best


def expression_hash(expr: str) -> str:
    """表达式规范化 hash (用于快速去重)"""
    tree = parse_expression(expr)
    if tree is None:
        return hashlib.md5(expr.encode()).hexdigest()[:16]
    canonical = tree.tree_str()
    return hashlib.md5(canonical.encode()).hexdigest()[:16]


# =========================================================================
# 1. 复杂度约束 (ComplexityGuard)
# =========================================================================
@dataclass
class ComplexityConfig:
    """复杂度阈值配置 (参考 QuantaAlpha FactorCoSTEERSettings)"""
    max_symbol_length: int = 250        # 表达式最大字符长度
    max_ast_nodes: int = 50             # AST 最大节点数
    max_ast_depth: int = 12             # AST 最大深度
    max_base_features: int = 6          # 最多使用的原始特征种类
    max_free_args_ratio: float = 0.5    # 数值常量 / 总节点 比例上限
    max_duplicated_subtree: int = 5     # 最大重复子树节点数


class ComplexityGuard:
    """
    因子复杂度守卫

    对应 QuantaAlpha 的:
    - FactorRegulator.is_expression_acceptable()
    - ComplexityChecker.check()
    """

    def __init__(self, config: ComplexityConfig = None):
        self.config = config or ComplexityConfig()

    def check(self, expression: str) -> Tuple[bool, Dict]:
        """
        检查因子表达式复杂度

        Returns
        -------
        (passed, details) : 是否通过 + 各项指标
        """
        cfg = self.config
        details = {}

        # 1. 字符长度
        sym_len = len(expression.strip())
        details["symbol_length"] = sym_len
        if sym_len > cfg.max_symbol_length:
            return False, {**details, "reason": f"symbol_length {sym_len} > {cfg.max_symbol_length}"}

        # 2. AST 解析
        tree = parse_expression(expression)
        if tree is None:
            return False, {**details, "reason": "parse_failed"}

        # 3. 节点数
        n_nodes = tree.size
        details["ast_nodes"] = n_nodes
        if n_nodes > cfg.max_ast_nodes:
            return False, {**details, "reason": f"ast_nodes {n_nodes} > {cfg.max_ast_nodes}"}

        # 4. 深度
        depth = tree.depth
        details["ast_depth"] = depth
        if depth > cfg.max_ast_depth:
            return False, {**details, "reason": f"ast_depth {depth} > {cfg.max_ast_depth}"}

        # 5. 基础特征数
        variables = tree.variables()
        base_feats = {v for v in variables if v in ("open", "high", "low", "close", "volume", "vwap", "amount")}
        details["base_features"] = len(base_feats)
        details["base_features_list"] = sorted(base_feats)
        if len(base_feats) > cfg.max_base_features:
            return False, {**details, "reason": f"base_features {len(base_feats)} > {cfg.max_base_features}"}

        # 6. 自由参数比
        n_nums = tree.numeric_count()
        free_ratio = n_nums / max(n_nodes, 1)
        details["free_args_ratio"] = round(free_ratio, 3)
        if free_ratio > cfg.max_free_args_ratio:
            return False, {**details, "reason": f"free_args_ratio {free_ratio:.2f} > {cfg.max_free_args_ratio}"}

        # 7. 内部重复子树 (自身内部)
        max_dup = self._find_internal_duplicates(tree)
        details["max_internal_dup"] = max_dup
        if max_dup > cfg.max_duplicated_subtree:
            return False, {**details, "reason": f"internal_dup {max_dup} > {cfg.max_duplicated_subtree}"}

        details["reason"] = "passed"
        return True, details

    def _find_internal_duplicates(self, tree: ASTNode) -> int:
        """检查表达式内部是否有大的重复子树"""
        subtrees = tree.all_subtrees()
        seen = {}
        max_dup_size = 0
        for st in subtrees:
            if st.size < 2:  # 忽略单节点
                continue
            key = st.tree_str()
            if key in seen:
                max_dup_size = max(max_dup_size, st.size)
            else:
                seen[key] = True
        return max_dup_size


# =========================================================================
# 2. 语义去重 (SemanticDedup)
# =========================================================================
class SemanticDedup:
    """
    因子语义去重: AST 子树匹配 + IC 值相关性

    对应 QuantaAlpha 的:
    - factor_ast.py → find_largest_common_subtree
    - runner.py → deduplicate_new_factors (IC > 0.99 剔除)
    - RedundancyChecker
    """

    def __init__(
        self,
        factor_zoo_path: Optional[str] = None,
        ast_dup_threshold: int = 5,
        ic_corr_threshold: float = 0.95,
    ):
        self.ast_dup_threshold = ast_dup_threshold
        self.ic_corr_threshold = ic_corr_threshold
        self.zoo_expressions = {}   # {name: expression}
        self.zoo_trees = {}         # {name: ASTNode}
        self.zoo_hashes = {}        # {hash: name}

        if factor_zoo_path and os.path.exists(factor_zoo_path):
            self._load_zoo(factor_zoo_path)

    def _load_zoo(self, path: str):
        """从因子池注册表加载已有因子"""
        with open(path) as f:
            registry = json.load(f)
        # 支持两种格式: {"factors": [...]} 或直接 [...]
        if isinstance(registry, list):
            entries = registry
        elif isinstance(registry, dict):
            entries = registry.get("factors", [])
        else:
            entries = []
        for entry in entries:
            name = entry.get("name", "")
            expr = entry.get("expression", "")
            if name and expr:
                self.zoo_expressions[name] = expr
                tree = parse_expression(expr)
                if tree:
                    self.zoo_trees[name] = tree
                    self.zoo_hashes[expression_hash(expr)] = name

    def check_ast_redundancy(self, expression: str) -> Tuple[bool, Dict]:
        """
        AST 子树去重: 检查候选因子与已有因子的最大公共子树

        Returns
        -------
        (passed, details): passed=True 表示不冗余
        """
        candidate_tree = parse_expression(expression)
        if candidate_tree is None:
            return True, {"reason": "parse_failed_skip"}

        # 快速 hash 完全匹配
        h = expression_hash(expression)
        if h in self.zoo_hashes:
            match_name = self.zoo_hashes[h]
            return False, {
                "reason": "exact_hash_match",
                "matched_factor": match_name,
                "matched_expr": self.zoo_expressions.get(match_name, ""),
            }

        # AST 最大公共子树
        max_common_size = 0
        most_similar = ""

        candidate_subtrees = {st.tree_str(): st.size for st in candidate_tree.all_subtrees() if st.size >= 2}

        for name, zoo_tree in self.zoo_trees.items():
            zoo_subtrees = {st.tree_str(): st.size for st in zoo_tree.all_subtrees() if st.size >= 2}

            # 求交集中最大的子树
            common_keys = set(candidate_subtrees.keys()) & set(zoo_subtrees.keys())
            if common_keys:
                largest = max(common_keys, key=lambda k: candidate_subtrees[k])
                size = candidate_subtrees[largest]
                if size > max_common_size:
                    max_common_size = size
                    most_similar = name

        details = {
            "max_common_subtree_size": max_common_size,
            "most_similar_factor": most_similar,
        }

        if max_common_size > self.ast_dup_threshold:
            return False, {**details, "reason": f"ast_common_subtree {max_common_size} > {self.ast_dup_threshold}"}

        return True, {**details, "reason": "passed"}

    def check_ic_correlation(
        self,
        candidate_ic: pd.Series,
        zoo_ic_dict: Dict[str, pd.Series],
    ) -> Tuple[bool, Dict]:
        """
        IC 值级别去重: 候选因子 IC 序列 与 已有因子 IC 序列 的相关性

        如果相关性 > threshold, 说明两因子本质相同
        """
        if candidate_ic is None or len(candidate_ic) < 30:
            return True, {"reason": "insufficient_data"}

        max_corr = 0.0
        most_corr_name = ""

        for name, zoo_ic in zoo_ic_dict.items():
            if zoo_ic is None or len(zoo_ic) < 30:
                continue
            # 对齐日期
            common = candidate_ic.index.intersection(zoo_ic.index)
            if len(common) < 30:
                continue
            corr = candidate_ic[common].corr(zoo_ic[common])
            if abs(corr) > max_corr:
                max_corr = abs(corr)
                most_corr_name = name

        details = {
            "max_ic_correlation": round(max_corr, 4),
            "most_correlated_factor": most_corr_name,
        }

        if max_corr > self.ic_corr_threshold:
            return False, {**details, "reason": f"ic_corr {max_corr:.3f} > {self.ic_corr_threshold}"}

        return True, {**details, "reason": "passed"}

    def add_to_zoo(self, name: str, expression: str):
        """动态添加因子到内存 zoo (用于批量去重)"""
        self.zoo_expressions[name] = expression
        tree = parse_expression(expression)
        if tree:
            self.zoo_trees[name] = tree
            self.zoo_hashes[expression_hash(expression)] = name


# =========================================================================
# 3. 统计检验过滤 (StatisticalFilter)
# =========================================================================
class StatisticalFilter:
    """
    因子统计特性过滤与衰减检测

    功能:
    - IC 绝对值门槛
    - ICIR 门槛
    - IC 滚动衰减检测 (近期 IC 是否显著低于历史)
    - 换手率惩罚 (高换手 = 高交易成本)
    - IC 半衰期估算
    """

    def __init__(
        self,
        min_ic: float = 0.02,
        min_icir: float = 0.1,
        min_ic_positive_ratio: float = 0.50,
        decay_window: int = 60,
        decay_threshold: float = 0.5,
        max_turnover: float = 0.8,
    ):
        self.min_ic = min_ic
        self.min_icir = min_icir
        self.min_ic_positive_ratio = min_ic_positive_ratio
        self.decay_window = decay_window    # 近期窗口 (交易日)
        self.decay_threshold = decay_threshold  # 近期IC/全期IC < 此值 → 衰减
        self.max_turnover = max_turnover

    def check(
        self,
        ic_series: Optional[pd.Series] = None,
        mean_ic: float = 0.0,
        icir: float = 0.0,
        ic_positive_ratio: float = 0.0,
        turnover: float = 0.0,
    ) -> Tuple[bool, Dict]:
        """
        统计检验过滤

        Returns
        -------
        (passed, details)
        """
        details = {}

        # 1. IC 门槛
        details["mean_ic"] = round(abs(mean_ic), 4)
        if abs(mean_ic) < self.min_ic:
            return False, {**details, "reason": f"ic {abs(mean_ic):.4f} < {self.min_ic}"}

        # 2. ICIR 门槛
        details["icir"] = round(abs(icir), 4)
        if abs(icir) < self.min_icir:
            return False, {**details, "reason": f"icir {abs(icir):.4f} < {self.min_icir}"}

        # 3. IC 正比例
        details["ic_positive_ratio"] = round(ic_positive_ratio, 3)
        if ic_positive_ratio < self.min_ic_positive_ratio:
            return False, {**details, "reason": f"ic_pos {ic_positive_ratio:.2f} < {self.min_ic_positive_ratio}"}

        # 4. 换手率
        if turnover > 0:
            details["turnover"] = round(turnover, 3)
            if turnover > self.max_turnover:
                return False, {**details, "reason": f"turnover {turnover:.2f} > {self.max_turnover}"}

        # 5. 衰减检测 (需要 IC 序列)
        if ic_series is not None and len(ic_series) > self.decay_window * 2:
            decay_info = self.detect_decay(ic_series)
            details.update(decay_info)
            if decay_info.get("is_decaying", False):
                details["reason"] = "factor_decaying"
                details["warning"] = True  # 衰减是告警不是硬拒
                # 不直接 return False, 只标记警告

        details["reason"] = details.get("reason", "passed")
        return True, details

    def detect_decay(self, ic_series: pd.Series) -> Dict:
        """
        检测因子 IC 衰减

        方法:
        1. 近期 IC 均值 / 全期 IC 均值 → 衰减比率
        2. IC 滚动均值的趋势 (线性回归斜率)
        3. IC 半衰期估算

        Returns
        -------
        dict: {is_decaying, decay_ratio, trend_slope, half_life, ...}
        """
        if len(ic_series) < 60:
            return {"is_decaying": False, "reason": "insufficient_data"}

        full_ic = float(ic_series.mean())
        recent_ic = float(ic_series.iloc[-self.decay_window:].mean())

        # 衰减比率
        decay_ratio = recent_ic / full_ic if abs(full_ic) > 1e-10 else 1.0

        # 趋势斜率 (滚动 IC 的线性回归)
        rolling_ic = ic_series.rolling(window=20, min_periods=10).mean().dropna()
        if len(rolling_ic) > 20:
            x = np.arange(len(rolling_ic))
            slope = np.polyfit(x, rolling_ic.values, 1)[0]
            # 年化: slope * 252 (每日)
            slope_annualized = slope * 252
        else:
            slope = 0.0
            slope_annualized = 0.0

        # 半衰期 (指数衰减拟合: IC(t) ≈ IC₀ * exp(-λt), half_life = ln2/λ)
        half_life = self._estimate_half_life(ic_series)

        is_decaying = decay_ratio < self.decay_threshold and slope < 0

        return {
            "is_decaying": is_decaying,
            "decay_ratio": round(decay_ratio, 3),
            "recent_ic": round(recent_ic, 4),
            "full_ic": round(full_ic, 4),
            "trend_slope": round(slope_annualized, 6),
            "half_life_days": half_life,
        }

    def _estimate_half_life(self, ic_series: pd.Series) -> Optional[int]:
        """
        估算 IC 半衰期 (Ornstein-Uhlenbeck 过程)

        使用 IC 序列的自回归系数: IC(t) = ρ * IC(t-1) + ε
        半衰期 = -ln(2) / ln(ρ)
        """
        if len(ic_series) < 30:
            return None
        ic = ic_series.dropna().values
        y = ic[1:]
        x = ic[:-1]
        if len(y) < 20 or np.std(x) < 1e-10:
            return None
        # OLS: y = ρx + c
        rho = np.corrcoef(x, y)[0, 1] * np.std(y) / np.std(x)
        rho = min(max(rho, 0.001), 0.999)  # clip
        half_life = int(-np.log(2) / np.log(rho))
        return max(half_life, 1)


# =========================================================================
# 4. 综合质量控制器 (FactorQualityController)
# =========================================================================
@dataclass
class QualityResult:
    """质量检查结果"""
    passed: bool
    complexity_passed: bool = True
    dedup_passed: bool = True
    stats_passed: bool = True
    complexity_details: Dict = field(default_factory=dict)
    dedup_details: Dict = field(default_factory=dict)
    stats_details: Dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


class FactorQualityController:
    """
    因子质量总控制器

    集成 ComplexityGuard + SemanticDedup + StatisticalFilter

    对应 QuantaAlpha 的 FactorQualityGate, 但:
    - 不依赖 LLM (去掉 ConsistencyChecker)
    - 不依赖 pyparsing (自研轻量 AST)
    - 可独立运行于任何通道 (GP / RD-Agent / QuantaAlpha)
    """

    def __init__(
        self,
        factor_zoo_path: Optional[str] = None,
        complexity_config: ComplexityConfig = None,
        ast_dup_threshold: int = 5,
        ic_corr_threshold: float = 0.95,
        min_ic: float = 0.02,
        min_icir: float = 0.1,
    ):
        self.complexity = ComplexityGuard(complexity_config)
        self.dedup = SemanticDedup(
            factor_zoo_path=factor_zoo_path,
            ast_dup_threshold=ast_dup_threshold,
            ic_corr_threshold=ic_corr_threshold,
        )
        self.stats = StatisticalFilter(min_ic=min_ic, min_icir=min_icir)

    def evaluate(
        self,
        expression: str,
        ic_series: Optional[pd.Series] = None,
        mean_ic: float = 0.0,
        icir: float = 0.0,
        ic_positive_ratio: float = 0.0,
        turnover: float = 0.0,
        zoo_ic_dict: Optional[Dict] = None,
        skip_dedup: bool = False,
        skip_stats: bool = False,
    ) -> QualityResult:
        """
        综合质量评估

        Parameters
        ----------
        expression : str
            因子表达式
        ic_series : Series, optional
            IC 时间序列 (用于衰减检测和 IC 去重)
        mean_ic, icir, ic_positive_ratio, turnover : 统计指标
        zoo_ic_dict : Dict[str, Series], optional
            已有因子的 IC 序列字典 (用于 IC 去重)
        skip_dedup, skip_stats : 跳过某些检查

        Returns
        -------
        QualityResult
        """
        warnings = []

        # 1. 复杂度检查
        cx_ok, cx_details = self.complexity.check(expression)

        # 2. 语义去重
        dd_ok = True
        dd_details = {}
        if not skip_dedup:
            dd_ok, dd_details = self.dedup.check_ast_redundancy(expression)
            # IC 去重
            if dd_ok and zoo_ic_dict and ic_series is not None:
                ic_ok, ic_dd = self.dedup.check_ic_correlation(ic_series, zoo_ic_dict)
                dd_details.update(ic_dd)
                if not ic_ok:
                    dd_ok = False

        # 3. 统计过滤
        st_ok = True
        st_details = {}
        if not skip_stats:
            st_ok, st_details = self.stats.check(
                ic_series=ic_series,
                mean_ic=mean_ic,
                icir=icir,
                ic_positive_ratio=ic_positive_ratio,
                turnover=turnover,
            )
            if st_details.get("warning"):
                warnings.append(f"因子可能正在衰减: decay_ratio={st_details.get('decay_ratio')}")
            if st_details.get("is_decaying"):
                warnings.append(f"IC 半衰期: {st_details.get('half_life_days')} 天")

        passed = cx_ok and dd_ok and st_ok

        return QualityResult(
            passed=passed,
            complexity_passed=cx_ok,
            dedup_passed=dd_ok,
            stats_passed=st_ok,
            complexity_details=cx_details,
            dedup_details=dd_details,
            stats_details=st_details,
            warnings=warnings,
        )

    def batch_evaluate(
        self,
        factors: List[Dict],
        zoo_ic_dict: Optional[Dict] = None,
    ) -> List[Tuple[Dict, QualityResult]]:
        """
        批量评估因子列表

        Parameters
        ----------
        factors : List[Dict]
            每个 dict 包含 "expression", "mean_ic", "icir" 等

        Returns
        -------
        List[(factor_dict, QualityResult)]
        """
        results = []
        for f in factors:
            result = self.evaluate(
                expression=f.get("expression", ""),
                mean_ic=f.get("mean_ic", f.get("pipeline_ic", 0)),
                icir=f.get("icir", f.get("pipeline_icir", 0)),
                ic_positive_ratio=f.get("ic_positive_ratio", f.get("pipeline_ic_positive", 0)),
                zoo_ic_dict=zoo_ic_dict,
            )
            results.append((f, result))

            # 通过的因子加入 dedup zoo (后续因子要和前面的比)
            if result.passed:
                self.dedup.add_to_zoo(
                    f.get("name", f.get("expression", "")),
                    f.get("expression", ""),
                )

        return results


# =========================================================================
# CLI
# =========================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="因子质量控制与抗衰减")
    parser.add_argument("--zoo", default=None, help="因子池 registry.json 路径")
    parser.add_argument("--validated", default=None, help="已验证因子 JSON 目录")
    parser.add_argument("--expr", default=None, help="单个表达式检查")
    args = parser.parse_args()

    PROJECT_ROOT = os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory")

    if args.expr:
        # 单个表达式检查
        ctrl = FactorQualityController(factor_zoo_path=args.zoo)
        result = ctrl.evaluate(args.expr)
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    elif args.validated:
        # 批量检查已验证因子
        import glob
        factors = []
        for path in sorted(glob.glob(os.path.join(args.validated, "validated_*.json"))):
            with open(path) as f:
                factors.append(json.load(f))

        zoo_path = args.zoo or os.path.join(PROJECT_ROOT, "factors", "zoo", "registry.json")
        ctrl = FactorQualityController(factor_zoo_path=zoo_path)
        results = ctrl.batch_evaluate(factors)

        print(f"\n{'='*60}")
        print(f"因子质量检查: {len(factors)} 个候选")
        print(f"{'='*60}")
        n_passed = 0
        for fmeta, qr in results:
            status = "✅" if qr.passed else "❌"
            name = fmeta.get("name", "?")
            expr = fmeta.get("expression", "?")[:50]
            print(f"  {status} {name}: {expr}")
            if not qr.complexity_passed:
                print(f"      复杂度: {qr.complexity_details.get('reason')}")
            if not qr.dedup_passed:
                print(f"      去重: {qr.dedup_details.get('reason')}")
            if not qr.stats_passed:
                print(f"      统计: {qr.stats_details.get('reason')}")
            if qr.warnings:
                for w in qr.warnings:
                    print(f"      ⚠️ {w}")
            if qr.passed:
                n_passed += 1
        print(f"\n结果: {n_passed}/{len(factors)} 通过质量控制")
    else:
        # 演示
        ctrl = FactorQualityController()
        test_exprs = [
            "cs_rank(log(div(low, close)))",
            "neg(close)",
            "volume",
            "div(add(mul(sub(log(div(high, low)), cs_rank(volume)), open), close), neg(volume))",  # 复杂
        ]
        for expr in test_exprs:
            r = ctrl.evaluate(expr, mean_ic=0.05, icir=0.3, ic_positive_ratio=0.6, skip_dedup=True)
            status = "✅" if r.passed else "❌"
            print(f"  {status} {expr[:60]}")
            print(f"      nodes={r.complexity_details.get('ast_nodes')}, "
                  f"depth={r.complexity_details.get('ast_depth')}, "
                  f"feats={r.complexity_details.get('base_features')}")
