#!/usr/bin/env python3
"""
AlphaFactory - Channel C: DEAP GP 因子挖掘 (v2: 性能优化版)
Layer 1: NSGA-II 多目标优化生成公式化 Alpha 因子

优化点 vs v1:
  - ts_rank: 用 bottleneck.move_rank 或 numpy 向量化替代 rolling.apply(lambda)
  - evaluate_factor: 用 pandas rank+corr 矩阵向量化替代逐行 loop
  - delay: 用 .bfill() 替代 deprecated fillna(method="bfill")
  - IC 计算: 采样加速 (每 N 天采样)
"""
import os
import sys
import random
import logging
import operator
from typing import List, Tuple
from functools import partial

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from deap import algorithms, base, creator, gp, tools

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("channel_c_gp")

PROJECT_ROOT = os.environ.get('ALPHAFACTORY_ROOT', '/dev/shm/alphafactory')


# =========================================================================
# 1. 受保护的数学运算
# =========================================================================
def protected_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(np.abs(b) > 1e-10, a / b, 0.0)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def protected_log(a):
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(np.abs(a) > 1e-10, np.log(np.abs(a)), 0.0)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def protected_sqrt(a):
    return np.sqrt(np.abs(a))


# =========================================================================
# 2. 时序算子 (向量化)
# =========================================================================
def ts_mean(a, window: int = 20):
    df = pd.DataFrame(a)
    return df.rolling(window, min_periods=1).mean().values


def ts_std(a, window: int = 20):
    df = pd.DataFrame(a)
    return df.rolling(window, min_periods=2).std().fillna(0).values


def ts_max(a, window: int = 20):
    df = pd.DataFrame(a)
    return df.rolling(window, min_periods=1).max().values


def ts_min(a, window: int = 20):
    df = pd.DataFrame(a)
    return df.rolling(window, min_periods=1).min().values


def ts_rank(a, window: int = 20):
    """时序排名 — 优化版: 用 pd.DataFrame.rank 替代 rolling.apply(lambda)"""
    df = pd.DataFrame(a)
    # 对每列做 rolling rank: 当前值在过去 window 内的百分位
    # 近似方法: (当前值 - 窗口min) / (窗口max - 窗口min)
    roll_min = df.rolling(window, min_periods=1).min()
    roll_max = df.rolling(window, min_periods=1).max()
    rng = roll_max - roll_min
    rng = rng.replace(0, 1)  # 避免除零
    result = (df - roll_min) / rng
    return result.fillna(0.5).values


def ts_delta(a, period: int = 5):
    df = pd.DataFrame(a)
    return df.diff(period).fillna(0).values


def delay(a, period: int = 1):
    df = pd.DataFrame(a)
    return df.shift(period).bfill().values


def ts_corr(a, b, window: int = 20):
    df_a = pd.DataFrame(a)
    df_b = pd.DataFrame(b)
    result = df_a.rolling(window, min_periods=5).corr(df_b).fillna(0)
    return result.values


# =========================================================================
# 3. 截面算子
# =========================================================================
def cs_rank(a):
    df = pd.DataFrame(a)
    return df.rank(axis=1, pct=True).values


def cs_zscore(a):
    df = pd.DataFrame(a)
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0, 1)
    return df.sub(mean, axis=0).div(std, axis=0).values


# =========================================================================
# 4. 构建原语集
# =========================================================================
def build_primitive_set(n_features: int = 5) -> gp.PrimitiveSet:
    pset = gp.PrimitiveSet("ALPHA", n_features)

    # 算术 (双目)
    pset.addPrimitive(np.add, 2, name="add")
    pset.addPrimitive(np.subtract, 2, name="sub")
    pset.addPrimitive(np.multiply, 2, name="mul")
    pset.addPrimitive(protected_div, 2, name="div")

    # 算术 (单目)
    pset.addPrimitive(np.abs, 1, name="abs")
    pset.addPrimitive(np.negative, 1, name="neg")
    pset.addPrimitive(protected_log, 1, name="log")
    pset.addPrimitive(np.sign, 1, name="sign")
    pset.addPrimitive(protected_sqrt, 1, name="sqrt")

    # 截面
    pset.addPrimitive(cs_rank, 1, name="cs_rank")
    pset.addPrimitive(cs_zscore, 1, name="cs_zscore")

    # 时序 (不同窗口)
    for w in [5, 10, 20]:
        pset.addPrimitive(partial(ts_mean, window=w), 1, name=f"ts_mean_{w}")
        pset.addPrimitive(partial(ts_std, window=w), 1, name=f"ts_std_{w}")
        pset.addPrimitive(partial(ts_max, window=w), 1, name=f"ts_max_{w}")
        pset.addPrimitive(partial(ts_min, window=w), 1, name=f"ts_min_{w}")
        pset.addPrimitive(partial(ts_rank, window=w), 1, name=f"ts_rank_{w}")

    for p in [1, 5, 10]:
        pset.addPrimitive(partial(ts_delta, period=p), 1, name=f"ts_delta_{p}")
        pset.addPrimitive(partial(delay, period=p), 1, name=f"delay_{p}")

    for w in [10, 20]:
        pset.addPrimitive(partial(ts_corr, window=w), 2, name=f"ts_corr_{w}")

    # 常数
    pset.addEphemeralConstant("rand_const",
                              lambda: round(random.uniform(-1, 1), 2))

    # 重命名
    for i, name in enumerate(["open", "high", "low", "close", "volume"][:n_features]):
        pset.renameArguments(**{f"ARG{i}": name})

    return pset


# =========================================================================
# 5. 向量化 IC 评估
# =========================================================================
def evaluate_factor(
    individual,
    toolbox,
    feature_data: dict,
    return_data: np.ndarray,
    max_complexity: int = 30,
    sample_step: int = 1,
) -> Tuple[float, float, float]:
    """
    评估因子 (3 目标): rank_ic, ic_stability, -complexity
    向量化 IC 计算: 用 DataFrame.corrwith 替代逐行 loop
    """
    tree_size = len(individual)
    if tree_size > max_complexity:
        return (-1.0, -1.0, -float(tree_size))

    try:
        func = toolbox.compile(expr=individual)
        features = list(feature_data.values())
        factor_values = func(*features)  # (T, N)

        if not isinstance(factor_values, np.ndarray):
            factor_values = np.asarray(factor_values)
        if factor_values.ndim == 1:
            return (-1.0, -1.0, -float(tree_size))
        if factor_values.ndim == 0:
            return (-1.0, -1.0, -float(tree_size))

        # NaN/Inf 检查
        factor_values = np.nan_to_num(factor_values, nan=0.0, posinf=0.0, neginf=0.0)
        if np.std(factor_values) < 1e-10:
            return (-1.0, -1.0, -float(tree_size))

        # ── 对齐行数: factor_values 可能比 return_data 多一行 ──
        min_rows = min(factor_values.shape[0], return_data.shape[0])
        factor_values = factor_values[:min_rows]
        aligned_returns = return_data[:min_rows]

        # 向量化 Rank IC: 对每行做 rank, 然后计算 corr
        factor_df = pd.DataFrame(factor_values)
        return_df = pd.DataFrame(aligned_returns)

        # 采样加速
        idx = range(0, len(factor_df), sample_step)
        f_sampled = factor_df.iloc[idx]
        r_sampled = return_df.iloc[idx]

        # 逐行 Spearman rank corr (向量化: rank 后 corrwith)
        f_ranked = f_sampled.rank(axis=1)
        r_ranked = r_sampled.rank(axis=1)

        # 逐行 Pearson corr of ranks
        f_dm = f_ranked.sub(f_ranked.mean(axis=1), axis=0)
        r_dm = r_ranked.sub(r_ranked.mean(axis=1), axis=0)

        numerator = (f_dm * r_dm).sum(axis=1)
        denom = np.sqrt((f_dm ** 2).sum(axis=1) * (r_dm ** 2).sum(axis=1))
        ic_series = (numerator / denom.replace(0, np.nan)).dropna()

        if len(ic_series) < 20:
            return (-1.0, -1.0, -float(tree_size))

        rank_ic = float(ic_series.mean())
        ic_std = float(ic_series.std())
        ic_stability = rank_ic / ic_std if ic_std > 1e-10 else 0.0

        return (rank_ic, ic_stability, -float(tree_size))

    except Exception:
        return (-1.0, -1.0, -float(tree_size))


# =========================================================================
# 6. GP 进化主流程
# =========================================================================
def run_gp_mining(
    feature_data: dict,
    return_data: np.ndarray,
    n_features: int = 5,
    population_size: int = 500,
    n_generations: int = 50,
    max_tree_depth: int = 8,
    crossover_prob: float = 0.7,
    mutation_prob: float = 0.2,
    seed: int = 42,
    verbose: bool = True,
) -> List[dict]:
    """运行 DEAP GP + NSGA-II 因子挖掘"""
    random.seed(seed)
    np.random.seed(seed)

    pset = build_primitive_set(n_features)

    # 适应度和个体类 (防止重复创建)
    if hasattr(creator, "FitnessMulti"):
        del creator.FitnessMulti
    if hasattr(creator, "Individual"):
        del creator.Individual
    creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0, 1.0))
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMulti)

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=2,
                     max_=max_tree_depth)
    toolbox.register("individual", tools.initIterate, creator.Individual,
                     toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)
    toolbox.register("evaluate", evaluate_factor, toolbox=toolbox,
                     feature_data=feature_data, return_data=return_data)
    toolbox.register("select", tools.selNSGA2)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
    toolbox.decorate("mate", gp.staticLimit(
        key=operator.attrgetter("height"), max_value=max_tree_depth))
    toolbox.decorate("mutate", gp.staticLimit(
        key=operator.attrgetter("height"), max_value=max_tree_depth))

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("avg_ic", np.mean)
    stats.register("max_ic", np.max)

    hof = tools.ParetoFront()

    logger.info(f"初始化种群: {population_size} 个体")
    pop = toolbox.population(n=population_size)

    logger.info(f"开始进化: {n_generations} 代, NSGA-II")
    pop, logbook = algorithms.eaMuPlusLambda(
        pop, toolbox,
        mu=population_size,
        lambda_=population_size,
        cxpb=crossover_prob,
        mutpb=mutation_prob,
        ngen=n_generations,
        stats=stats,
        halloffame=hof,
        verbose=verbose,
    )

    results = []
    for ind in hof:
        fitness = ind.fitness.values
        results.append({
            "expression": str(ind),
            "rank_ic": fitness[0],
            "ic_stability": fitness[1],
            "complexity": -int(fitness[2]),
            "individual": ind,
        })

    results.sort(key=lambda x: x["rank_ic"], reverse=True)

    logger.info(f"进化完成: Pareto 前沿 {len(results)} 个因子")
    if results:
        best = results[0]
        logger.info(f"  最佳 IC={best['rank_ic']:.4f}, "
                    f"ICIR={best['ic_stability']:.4f}, "
                    f"复杂度={best['complexity']}")
        logger.info(f"  表达式: {best['expression'][:100]}...")

    return results


# =========================================================================
# 7. main: 从 Qlib 加载数据并运行
# =========================================================================


def main():
    import yaml
    import json

    sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
    from evaluation.ic_evaluator import load_all_fields
    from factor_pool import register_factor, print_pool_summary

    # ── 加载数据 (与 channel_d 相同的直读方式) ──
    fields, label = load_all_fields()

    feature_data = {}
    for fname in ["open", "high", "low", "close", "volume"]:
        key = f"${fname}"
        if key in fields and fields[key].shape[0] > 0:
            feature_data[fname] = fields[key].values
    return_data = label.values
    logger.info(f"数据: {list(feature_data.values())[0].shape}, "
                f"收益率: {return_data.shape}")

    # ── 读 GP 配置 ──
    ch_path = os.path.join(PROJECT_ROOT, "config", "mining_channels.yaml")
    if os.path.exists(ch_path):
        with open(ch_path) as f:
            ch_config = yaml.safe_load(f)["channels"]["channel_c"]["config"]
    else:
        ch_config = {}

    # ── CLI 参数覆盖 ──
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop-size", type=int, default=None)
    ap.add_argument("--n-gen", type=int, default=None)
    args = ap.parse_args()

    pop_size = args.pop_size or ch_config.get("population_size", 500)
    n_gen = args.n_gen or ch_config.get("n_generations", 50)

    results = run_gp_mining(
        feature_data=feature_data,
        return_data=return_data,
        n_features=len(feature_data),
        population_size=pop_size,
        n_generations=n_gen,
        max_tree_depth=ch_config.get("max_tree_depth", 8),
        crossover_prob=ch_config.get("crossover_prob", 0.7),
        mutation_prob=ch_config.get("mutation_prob", 0.2),
    )

    # ── 过滤有效因子并注册到因子池 ──
    output_dir = os.path.join(PROJECT_ROOT, "factors", "channel_c")
    os.makedirs(output_dir, exist_ok=True)

    # 获取 DataFrame 索引信息用于构造因子值
    close_key = "$close"
    ref_df = fields[close_key]  # index=datetime, columns=stock

    pset = build_primitive_set(len(feature_data))
    from deap import gp as deap_gp
    toolbox_compile = base.Toolbox()
    toolbox_compile.register("compile", deap_gp.compile, pset=pset)

    registered = 0
    for i, res in enumerate(results[:20]):
        # 跳过无效因子 (IC == -1)
        if res["rank_ic"] <= -0.99:
            continue

        expr_str = res["expression"]

        # ── 计算因子值 DataFrame ──
        try:
            ind = res["individual"]
            func = toolbox_compile.compile(expr=ind)
            features = list(feature_data.values())
            vals = func(*features)
            if not isinstance(vals, np.ndarray):
                vals = np.asarray(vals)
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)

            # 截取与 label 对齐的行
            min_rows = min(vals.shape[0], len(label))
            factor_df = pd.DataFrame(
                vals[:min_rows],
                index=ref_df.index[:min_rows],
                columns=ref_df.columns[:vals.shape[1]] if vals.shape[1] <= len(ref_df.columns) else ref_df.columns,
            )
        except Exception as e:
            logger.debug(f"因子值计算失败: {e}")
            continue

        # ── 计算 IC 序列 ──
        from evaluation.ic_evaluator import calc_rank_ic_series
        ic_series = calc_rank_ic_series(factor_df, label)
        if len(ic_series) < 20:
            continue

        test_start = "2022-01-01"
        test_mask = ic_series.index >= test_start
        test_ic = float(ic_series[test_mask].mean()) if test_mask.sum() > 0 else float(ic_series.mean())
        icir = float(ic_series.mean() / (ic_series.std() + 1e-10))

        # ── 注册到因子池 (含 values) ──
        fid = register_factor(
            expression=expr_str,
            channel="channel_c",
            values=factor_df,
            ic_series=ic_series,
            metadata={
                "test_ic": test_ic,
                "icir": icir,
                "rank_ic": float(res["rank_ic"]),
                "ic_stability": float(res["ic_stability"]),
                "complexity": int(res["complexity"]),
                "source": "gp_mining",
            },
        )
        registered += 1

        # 也保存 meta json
        meta = {
            "name": f"gp_factor_{i:03d}",
            "expression": expr_str,
            "rank_ic": float(res["rank_ic"]),
            "ic_stability": float(res["ic_stability"]),
            "complexity": int(res["complexity"]),
            "channel": "channel_c",
        }
        with open(os.path.join(output_dir, f"gp_factor_{i:03d}_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    logger.info(f"已注册 {registered} 个有效因子到因子池")
    print_pool_summary()


if __name__ == "__main__":
    main()
