# 🏭 AlphaFactory — 端到端量化因子研究系统 v2.0

> **多通道因子挖掘 → ICIR 动态组合 → Strategy Lab 多策略回测 → 衰减监控闭环**

---

## 一、系统架构总览

AlphaFactory 是一个 **6 层流水线**（Pipeline）的量化因子研究系统，运行于服务器 `/dev/shm/alphafactory`。核心理念：用多条独立的因子挖掘通道并行产出候选因子，经统一的质量控制和组合引擎融合为 **Mega-Alpha** 信号，再通过 Strategy Lab 广泛搜索最优策略参数。

```
Layer 0  数据层         Ricequant → CSV → Qlib Binary
Layer 1  因子挖掘层     Channel A/B/C/D/E 并行挖掘
Layer 2  因子池层       Factor Zoo (注册/去重/筛选/衰减标记)
Layer 3  组合层         AlphaForge 动态 ICIR 加权 + Bayesian 优化
Layer 4  验证 & 回测层  DSR + CPCV 验证 → Qlib 原生回测 + Strategy Lab
Layer 5  交易执行层     HRP 优化 + 风控 → vnpy CTA 策略 → 衰减监控
```

---

## 二、完整目录结构

```
/dev/shm/alphafactory/
├── config/                          # 配置中心
│   ├── __init__.py
│   ├── settings.py                  # 全局常量 (路径/阈值/参数)
│   ├── qlib_config.yaml             # Qlib 初始化 + 回测参数
│   ├── rdagent_config.yaml          # RD-Agent / LLM 配置
│   ├── mining_channels.yaml         # GP 挖掘参数 (种群大小/代数/变异率)
│   └── trading_limits.yaml          # 交易硬限制 (仓位/止损/熔断)
│
├── data/                            # 数据层 (Layer 0)
│   ├── raw/                         # 原始 Parquet (Ricequant 拉取)
│   │   ├── daily_bars.parquet       # 全市场日频 OHLCV
│   │   ├── adjust_factor.parquet    # 复权因子
│   │   └── csi300_index.parquet     # CSI300 指数日线
│   ├── cache/
│   │   └── per_stock_csv/           # 每股一个 CSV (Qlib 格式中间产物)
│   │       ├── SH000300.csv         # CSI300 指数
│   │       ├── SH600000.csv         # 个股...
│   │       └── ...                  # ~800+ 只股票
│   ├── qlib_binary/                 # Qlib 二进制数据 (最终格式)
│   │   ├── calendars/day.txt        # 交易日历
│   │   ├── instruments/
│   │   │   ├── all.txt              # 全市场 instrument list
│   │   │   └── csi300.txt           # CSI300 成分股
│   │   └── features/                # 每股一个子目录 (全小写!)
│   │       ├── sh600000/
│   │       │   ├── open.day.bin     # 4字节header + float32数组
│   │       │   ├── close.day.bin
│   │       │   ├── high.day.bin
│   │       │   ├── low.day.bin
│   │       │   ├── volume.day.bin
│   │       │   ├── amount.day.bin
│   │       │   ├── vwap.day.bin
│   │       │   └── factor.day.bin
│   │       └── ...
│   ├── bench_nav_sh000300.csv       # CSI300 基准净值 (date, bench_nav)
│   └── master_ohclv.parquet         # 全市场宽表 (可选缓存)
│
├── factors/                         # 因子存储 (Layer 1-2)
│   ├── channel_a/                   # QuantaAlpha 产出
│   │   └── quantaalpha_expr_*.txt   # 提取的因子表达式列表
│   ├── channel_b/                   # AlphaGen RL 产出 (空, 数据在 alphagen_rl/out/)
│   ├── channel_c/                   # GP 遗传规划产出
│   │   └── gp_factor_*_meta.json    # 每个因子的元数据
│   ├── channel_d/                   # RD-Agent 模板/LLM 产出 (空, 直接入 zoo)
│   ├── channel_e/                   # 因子交互通道 (空, 直接入 zoo)
│   ├── zoo/                         # ★ 因子池 (Factor Zoo)
│   │   ├── registry.json            # 统一索引 (所有因子的 meta 列表)
│   │   ├── {factor_id}.parquet      # 因子值矩阵 (index=date, cols=stock)
│   │   └── {factor_id}_ic.parquet   # 逐日 Rank IC 序列
│   └── validated/                   # ★ 验证后输出
│       ├── mega_alpha.parquet       # Mega-Alpha 信号矩阵
│       ├── pred.pkl                 # Qlib 格式预测 (MultiIndex Series)
│       ├── nav_series.parquet       # Qlib 回测净值
│       ├── backtest_metrics.json    # Qlib 回测指标
│       ├── backtest_metrics_mega_alpha.json
│       ├── backtest_report_mega_alpha.parquet
│       ├── screened_whitelist.json   # 三层筛选后的白名单
│       ├── screening_report.json     # 筛选漏斗统计
│       ├── combination_report.json   # 组合引擎报告
│       ├── weight_history.json       # 动态权重变化历史
│       ├── mega_alpha_quality.json   # Mega-Alpha IC/ICIR 指标
│       ├── validation_report.json    # DSR + CPCV 验证报告
│       ├── pipeline_report.json      # 完整 Pipeline 运行报告
│       ├── stage6_final_report.json  # 总报告
│       └── strategy_lab/             # ★ Strategy Lab 多策略回测
│           ├── strategy_lab_results.json  # 全部策略排行榜
│           ├── bench_nav.parquet          # 基准净值 (裁剪对齐)
│           ├── nav_megaalpha_*.parquet    # 各策略净值曲线
│           └── nav_factor_*.parquet      # 单因子策略净值
│
├── scripts/                         # 核心脚本
│   ├── pipeline.py                  # ★ 主管线编排器
│   ├── data_pipeline/
│   │   └── data_pipeline.py         # Ricequant → CSV → Qlib Binary 全流程
│   ├── mining/                      # Layer 1: 因子挖掘
│   │   ├── channel_a_quantaalpha.py # Channel A: QuantaAlpha 日志提取
│   │   ├── channel_b_alphagen.py    # Channel B: AlphaGen RL 因子提取
│   │   ├── channel_c_gp.py         # Channel C: DEAP GP 遗传规划
│   │   ├── channel_d_rdagent.py    # Channel D: RD-Agent 模板/LLM
│   │   └── factor_interaction.py    # Channel E: 因子交互发现
│   ├── evaluation/                  # IC 评估引擎
│   │   ├── expression_eval.py       # 统一因子表达式求值器
│   │   └── ic_evaluator.py          # 批量 Rank IC 计算
│   ├── factor_pool.py               # Layer 2: 因子池 CRUD
│   ├── factor_screening.py          # 三层筛选漏斗
│   ├── factor_decay.py              # 因子质量控制 (复杂度/去重/衰减)
│   ├── factor_preprocess.py         # 因子预处理 (去极值/标准化/正交化)
│   ├── combination/
│   │   └── combine_factors.py       # Layer 3: AlphaForge 动态组合
│   ├── validation/
│   │   └── validate_factors.py      # Layer 4: DSR + CPCV 验证
│   ├── backtest/
│   │   ├── qlib_backtest.py         # Qlib 原生回测引擎
│   │   └── multi_strategy_backtest.py # Strategy Lab 多策略回测
│   ├── portfolio/
│   │   ├── optimizer.py             # HRP + Alpha Tilt 组合优化
│   │   └── risk_check.py            # 交易前风控 (ST/涨跌停/换手预算)
│   └── weekly_update.py             # 周更新编排 (数据+挖掘+验证)
│
├── trading/                         # Layer 5: 交易执行
│   ├── mega_alpha_strategy.py       # vnpy CTA 策略 (月末再平衡 Top30)
│   ├── sim_runner.py                # Stage 7 模拟交易 (Kelly 仓位对比)
│   └── decay_monitor.py             # Alpha 衰减监控 (滚动 Sharpe 触发重挖)
│
├── alphagen_rl/                     # AlphaGen RL 源码 (外部依赖)
├── repos/
│   ├── AlphaForge/                  # AlphaForge 源码
│   └── QuantaAlpha/                 # QuantaAlpha 源码
│
├── logs/
│   ├── mlflow/                      # MLflow 追踪 (回测指标)
│   └── rdagent/                     # RD-Agent LLM 对话日志
│
├── dashboard.py                     # ★ Streamlit Dashboard
├── run_all.py                       # 一键全流程
├── pyproject.toml                   # 项目元数据
└── README.md                        # 本文档
```

---

## 三、数据层详解 (Layer 0)

### 3.1 Qlib Binary 格式

每个 `.day.bin` 文件的结构：

| 偏移 | 长度 | 类型 | 含义 |
|------|------|------|------|
| 0 | 4 bytes | float32 (小端) | `start_index` — 该股票首日在 calendar 中的偏移 |
| 4 | N×4 bytes | float32[] | 从 `start_index` 到最后一天的连续数据，缺失填 NaN |

**关键注意事项：**
- 目录名**必须全小写**（`sh600000` 而非 `SH600000`），Qlib 0.9.6 的 `file_storage.py` 使用 `instrument.lower()` 查找。
- fields 包含: `open`, `close`, `high`, `low`, `volume`, `amount`, `vwap`, `factor`。

### 3.2 bench_nav_sh000300.csv

| 列名 | 类型 | 说明 |
|------|------|------|
| date | str (YYYY-MM-DD) | 交易日 |
| bench_nav | float | 以首日收盘价为基准的归一化净值 |

### 3.3 per_stock_csv 格式

每只股票一个 CSV，列为: `date, open, close, high, low, volume, amount, vwap, factor`。index 为日期字符串。

---

## 四、五条挖掘通道详解 (Layer 1)

### 4.1 Channel A — QuantaAlpha (LLM 因子研究员)

| 项目 | 说明 |
|------|------|
| **脚本** | `scripts/mining/channel_a_quantaalpha.py` |
| **原理** | 调用 QuantaAlpha 仓库的 `run.sh`，传入自然语言研究方向，LLM 自动生成因子假设并验证 |
| **运行** | `python scripts/mining/channel_a_quantaalpha.py run --n-factors 40` |
| **提取** | `python scripts/mining/channel_a_quantaalpha.py extract --log log_quantaalpha.log` |
| **输入** | QuantaAlpha 日志文件 (`log_quantaalpha.log`) |
| **输出** | `factors/channel_a/quantaalpha_expr_YYYYMMDD_HHMMSS.txt` — 表达式文本文件 |
| **注册** | 自动调用 `factor_pool.register_factor(channel="channel_a")` |
| **表达式格式** | Qlib 风格: `Div(Sub($close,Ref($close,20)),Ref($close,20))` |
| **关键变量** | `QUANTAALPHA_DIR = repos/QuantaAlpha`, `FACTOR_EXPR_PAT` 正则匹配 |

QuantaAlpha 挖掘 → 日志输出 factor_expression: ...
↓
channel_a_quantaalpha.py extract → 用正则 factor_expression:\s*(.+) 提取表达式 → 写入 factors/channel_a/quantaalpha_expr_*.txt（纯文本备份） → 调用 factor_pool.register_factor() 写入 factors/zoo/registry.json
↓
ic_evaluator.py → 遍历 registry 中 has_ic_series=false 的因子 → 调用 ExpressionEvaluator.evaluate(expr) 解析表达式 

### 4.2 Channel B — AlphaGen RL (强化学习)

| 项目 | 说明 |
|------|------|
| **脚本** | `scripts/mining/channel_b_alphagen.py` |
| **原理** | Maskable PPO 强化学习在表达式空间搜索最优因子组合 |
| **运行** | `python scripts/mining/channel_b_alphagen.py run --seeds 0,42,123 --steps 100000` |
| **提取** | `python scripts/mining/channel_b_alphagen.py extract` |
| **输入** | `alphagen_rl/out/results/**/pool*.json` — 训练产出的因子池 |
| **输出** | 自动注册到 `factors/zoo/` |
| **去重** | 跨 seed 去重: 相同表达式取 `abs_weight` 最大的 |
| **关键变量** | `ALPHAGEN_DIR`, `RESULTS_DIR`, `pool_capacity=20` |

### 4.3 Channel C — GP 遗传规划 (DEAP NSGA-II)

| 项目 | 说明 |
|------|------|
| **脚本** | `scripts/mining/channel_c_gp.py` |
| **原理** | NSGA-II 多目标优化，同时最大化 Rank IC、IC 稳定性、最小化复杂度 |
| **运行** | `python scripts/mining/channel_c_gp.py --pop-size 500 --n-gen 50` |
| **输入** | Qlib Binary 数据 (通过 `ic_evaluator.load_all_fields()`) |
| **输出** | `factors/channel_c/gp_factor_*_meta.json` + 自动注册到 zoo |
| **配置** | `config/mining_channels.yaml` → `channels.channel_c.config` |
| **原语集** | 算术(add/sub/mul/div/neg/log/abs/sign/sqrt) + 截面(cs_rank/cs_zscore) + 时序(ts_mean/std/max/min/rank/delta/delay/corr, 窗口 5/10/20) |
| **关键参数** | `population_size=500`, `n_generations=50`, `max_tree_depth=8`, `crossover_prob=0.7`, `mutation_prob=0.2` |
| **IC 计算优化** | 向量化 Rank IC (DataFrame.rank + corrwith), 采样加速 |

### 4.4 Channel D — RD-Agent (模板 + LLM 迭代)

| 项目 | 说明 |
|------|------|
| **脚本** | `scripts/mining/channel_d_rdagent.py` |
| **模板模式** | 25 个内置经典因子表达式 (动量/波动/量价), 直接评估入库 |
| **LLM 模式** | 调用 LLM (DeepSeek/Kimi/OpenAI) 提出因子假设, 自动验证, 反馈迭代 |
| **运行** | `python scripts/mining/channel_d_rdagent.py --mode template` 或 `--mode llm --max-iter 10` |
| **输入** | Qlib Binary 数据 + LLM API (通过 `.env` 配置) |
| **输出** | 自动注册到 `factors/zoo/`, LLM 日志存 `logs/rdagent/` |
| **API 配置** | `.env` 中设置 `OPENAI_API_KEY`, `OPENAI_BASE_URL`, 自动推断模型名 |
| **关键参数** | `min_ic=0.01`, `min_icir=0.05`, `factors_per_round=5` |

### 4.5 Channel E — 因子交互发现

| 项目 | 说明 |
|------|------|
| **脚本** | `scripts/mining/factor_interaction.py` |
| **原理** | 对 top-K 因子两两组合, 测试 Mul/Div/Sub/CondRank 交互项的增量 IC |
| **运行** | `python scripts/mining/factor_interaction.py --top-k 20` |
| **输入** | 因子池 `registry.json` 中 top 因子 |
| **输出** | `factor_interaction_results.json` + 注册到 `channel_e` |
| **通过条件** | 交互因子 |test_IC| > max(parent_a IC, parent_b IC) × 1.05 |

---

## 五、因子池 (Factor Zoo) — Layer 2

### 5.1 registry.json 数据格式

```json
[
  {
    "factor_id": "channel_d_a3c2f8ae",     // {channel}_{md5(expression)[:8]}
    "expression": "Div(Sub($close,Ref($close,20)),Ref($close,20))",
    "channel": "channel_d",
    "registered_at": "2026-03-21T21:33:43",
    "status": "active",                     // active / decayed / deprecated
    "mean_ic": 0.0312,
    "ic_std": 0.089,
    "icir": 0.351,
    "train_ic": 0.035,
    "train_icir": 0.4,
    "test_ic": 0.028,
    "test_icir": 0.31,
    "ic_decay": -0.003,
    "has_values": true,
    "has_ic_series": true,
    "n_dates": 2200,
    "n_stocks": 800,
    "date_range": ["2016-06-01", "2025-12-31"]
  }
]
```

### 5.2 三层筛选漏斗 (`factor_screening.py`)

| 层 | 逻辑 | 默认阈值 | 输出 |
|----|------|----------|------|
| Layer 1 | |mean_IC| ≥ 阈值 **且** |ICIR| ≥ 阈值 | IC ≥ 0.008, ICIR ≥ 0.02 (C/D 通道宽松: IC ≥ 0.01) | 硬阈值过滤 |
| Layer 2 | 训练→测试 IC 方向不翻转，衰减幅度 < 50% | `max_decay=0.50` | 衰减检测 |
| Layer 3 | IC 序列层次聚类, 同簇保留 |ICIR| 最高 | `corr_threshold=0.70` | 去重 |

输入: `factors/zoo/registry.json` (~80+ 因子)
输出: `factors/validated/screened_whitelist.json` (~15-20 因子)

### 5.3 因子质量控制 (`factor_decay.py`)

三大防线: **复杂度约束** (AST 节点数 ≤ 50, 深度 ≤ 12, 基础特征 ≤ 6) → **语义去重** (AST 公共子树 + IC 相关性 > 0.95 剔除) → **统计过滤** (滚动 IC 衰减检测 + 半衰期估算)。

---

## 六、组合引擎 (Layer 3)

### AlphaForge 动态因子组合 (`combine_factors.py`)

核心算法 (来自 KDD 2024 AlphaForge):
1. **滚动 EWMA-ICIR**: 每日计算各因子近期表现 (lookback=252, halflife=63)
2. **动态 top-K 选择**: 选 |ICIR| 最高的 15 个因子, 负 IC 因子自动取反
3. **Bayesian 权重优化**: 在验证窗口 (60 天) 上用 Optuna TPE 搜索最优权重, 目标函数为平均 Rank IC
4. **z-score 标准化 + 加权合成**: 截面 z-score 后按优化权重加权求和
5. **(可选) LightGBM Stacking**: 非线性修正

输出:
- `mega_alpha.parquet` — 信号矩阵 (date × stock)
- `pred.pkl` — Qlib MultiIndex Series
- `weight_history.json` — 每次再平衡的权重快照

---

## 七、验证与回测 (Layer 4)

### 7.1 因子验证 (`validate_factors.py`)

| 方法 | 说明 |
|------|------|
| **DSR** (Deflated Sharpe Ratio) | 多重检验校正后的 Sharpe 显著性, 防止数据窥探 |
| **CPCV** (Combinatorial Purged CV) | 10-fold × C(10,2) = 45 组合, 带清除窗口和 embargo, 计算过拟合概率 (PBO) |
| **多空收益** | Top 20% vs Bottom 20% 的年化收益、Sharpe、最大回撤 |

通过条件: `mean_IC > 0.02` 且 `ICIR > 0.5` 且 `CPCV.passed` (PBO < 0.5)

### 7.2 Qlib 原生回测 (`qlib_backtest.py`)

- 策略: `TopkDropoutStrategy` (Top-50, 每期最多换 5 只, T+1)
- 成本: 买入 0.05% 佣金 + 卖出 0.05% 佣金 + 0.1% 印花税
- 基准: 外部 SH000300 CSV 叠加 (绕过 Qlib 内置 benchmark 缺失)
- 风险分析: 超额收益 (含/不含成本) + `risk_analysis`

### 7.3 Strategy Lab (`multi_strategy_backtest.py`)

广泛搜索策略超参数空间:

| 维度 | 取值 |
|------|------|
| 调仓频率 | Daily / Weekly / Biweekly / Monthly |
| 持仓数 | 20 / 30 / 50 |
| Kelly 系数 | 0.5 / 1.0 |
| 换手限制 | 不限 / ≤30% |
| 信号源 | Mega-Alpha / 单因子 (top-5 by ICIR) |

共生成 ~20 个策略配置, 统一在相同时间窗口回测, 输出排行榜和净值曲线。

---

## 八、交易执行层 (Layer 5)

### 8.1 组合优化 (`portfolio/optimizer.py`)
HRP (Hierarchical Risk Parity) + Alpha Tilt: 先用 HRP 得到风险平价权重, 再按 Mega-Alpha 分数做 alpha 倾斜 (tilt_strength=0.3), 最后裁剪至约束 (单股 ≤10%, 单行业 ≤30%)。

### 8.2 风控 (`portfolio/risk_check.py`)
交易前检查: ST 过滤、涨停不买/跌停不卖、停牌维持仓位、日换手预算 ≤30%。

### 8.3 衰减监控 (`trading/decay_monitor.py`)
滚动 Sharpe (60 天窗口) < 0.15 时自动触发 RD-Agent LLM 重新挖掘因子, 冷却期 30 天。

### 8.4 交易限制 (`config/trading_limits.yaml`)
- 单股最大仓位 10%, 总杠杆 ≤1.0, 单行业 ≤30%, 最少持股 10 只
- 日亏损熔断 -3%, 最大回撤熔断 -15%, 移动止损 -8%
- Fractional Kelly = 0.5, 最大单次下注 15%
- 滑点 5bp, 单笔不超日均成交量 10%, 超 50 万拆单
- 连续亏损 5 天暂停, 恢复需人工审批

---

## 九、配置参数速查

### settings.py 核心参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `SCREEN_MIN_ABS_IC` | 0.008 | 筛选 IC 下限 |
| `SCREEN_MIN_ABS_ICIR` | 0.02 | 筛选 ICIR 下限 |
| `SCREEN_MAX_DECAY` | 0.50 | 最大允许衰减 |
| `SCREEN_CORR_THRESH` | 0.70 | 去重相关阈值 |
| `BACKTEST_TOP_N` | 30 | 回测持仓数 |
| `BACKTEST_COST_RATE` | 0.0015 | 单边手续费 |
| `DECAY_WINDOW` | 60 | 滚动 Sharpe 窗口 |
| `DECAY_THRESHOLD` | 0.15 | 衰减触发阈值 |
| `INTERACTION_TOP_K` | 20 | 交互扫描因子数 |
| `KELLY_HALF` | 0.5 | 半 Kelly |

### qlib_config.yaml 关键参数

| 参数 | 值 |
|------|-----|
| `qlib_init.provider_uri` | `/dev/shm/alphafactory/data/qlib_binary` |
| `data.train_start/end` | 2016-01-01 ~ 2022-12-31 |
| `data.valid_start/end` | 2023-01-01 ~ 2023-12-31 |
| `data.test_start/end` | 2024-01-01 ~ 2025-12-31 |
| `backtest.account` | 1 亿 |
| `exchange_kwargs.open_cost` | 0.0005 (万五) |
| `exchange_kwargs.close_cost` | 0.0015 (万五+千一印花税) |
| `strategy.topk` | 50 |
| `strategy.n_drop` | 5 |

---

## 十、完整运行流程

```bash
# 0. 环境准备
conda activate alphafactory
cd /dev/shm/alphafactory

# 1. 数据管道 (首次 / 需要更新数据时)
python scripts/data_pipeline/data_pipeline.py --action full --start 2016-01-01 --end 2025-12-31

# 2. 因子挖掘 (各通道可独立运行)
python scripts/mining/channel_c_gp.py --pop-size 500 --n-gen 50
python scripts/mining/channel_d_rdagent.py --mode template
python scripts/mining/channel_d_rdagent.py --mode llm --max-iter 10
python scripts/mining/channel_b_alphagen.py extract
python scripts/mining/channel_a_quantaalpha.py extract --log log_quantaalpha.log

# 3. IC 评估 (批量评估所有未评估因子)
python scripts/evaluation/ic_evaluator.py

# 4. 因子筛选 (三层漏斗)
python scripts/factor_screening.py

# 5. AlphaForge 动态组合
python scripts/combination/combine_factors.py --top-k 15 --opt-method bayesian

# 6. 验证 (DSR + CPCV)
python scripts/validation/validate_factors.py

# 7. Qlib 原生回测
python scripts/backtest/qlib_backtest.py --topk 50

# 8. Strategy Lab 多策略回测
python scripts/backtest/multi_strategy_backtest.py

# 9. 模拟交易
python trading/sim_runner.py

# 10. 启动 Dashboard
streamlit run dashboard.py --server.port 8501 --server.address 0.0.0.0

# --- 或者一键全流程 ---
python scripts/pipeline.py --full
```

---

## 十一、项目审查与完善建议

### 🔴 高优先级

1. **数据增量更新缺失**: `weekly_update.py` 引用了不存在的子模块 (`rq_fetcher`, `convert_to_qlib`, `generate_hdf5`)。应在 `data_pipeline/` 下实现增量拉取和追加逻辑，避免每次全量重建。

2. **因子组合中的前视偏差风险**: `combine_factors.py` 的 Bayesian 优化在 `val_dates` 上搜索权重，但未严格防止信号日期 ≤ 验证结束日期的情况。建议增加 embargo 窗口（至少 1 天）。

3. **`run_all.py` 未包含在压缩包中**: 项目根目录有 `run_all.py` 和 `run_all_report.json`，但不在代码包内，应补全或在 `pipeline.py` 中统一。

4. **缺少单元测试**: 整个项目无 `tests/` 目录。核心模块 (表达式求值器、IC 计算、因子池 CRUD) 应有自动化测试。

5. **`ExpressionEvaluator` 缺少 `change` 字段**: 涨跌停检测依赖 `$change` 字段，但 `expression_eval.py` 未加载该字段。

### 🟡 中优先级

6. **缺少行业中性化数据**: `factor_preprocess.py` 的 `neutralize()` 支持行业 + 市值中性化，但无行业映射数据源。建议从 Ricequant 拉取行业分类并存为 `data/industry_map.parquet`。

7. **GP 因子表达式与 Qlib 表达式不兼容**: Channel C 产出的是 Python 函数名格式 (`cs_rank(log(div(low, close)))`)，而 Channel D 产出的是 Qlib 格式 (`Div(Sub($close,Ref($close,20)),Ref($close,20))`)。`ExpressionEvaluator` 虽然两种都支持，但 `registry.json` 中混用两种格式，增加维护成本。建议统一为 Qlib 格式并添加转换层。

8. **Strategy Lab 回测引擎与 Qlib 回测独立**: `multi_strategy_backtest.py` 自行实现了一个简化回测引擎（等权、无涨跌停处理），与 `qlib_backtest.py` 的 Qlib 原生回测结果不可直接对比。建议在 Dashboard 中明确标注两种回测的差异。

9. **LLM 模式无 Prompt 版本管理**: Channel D 的 `system_prompt` 硬编码在代码中，无法追踪哪个版本的 prompt 产出了哪些因子。建议将 prompt 版本化并记录在因子 metadata 中。

10. **`decay_monitor.py` 依赖 `sim_runner.py` 的输出**: 衰减监控读取 `sim_nav_half_kelly_top50.parquet`，但如果 Stage 7 未运行则无法工作。应增加 fallback 逻辑（从 Strategy Lab 或 Qlib 回测净值中选择）。

### 🟢 低优先级

11. **Dashboard 缺少 IC 时序监控**: 当前 Dashboard 无法查看单个因子的 IC 时间序列走势、IC 分布直方图、因子间相关性热力图。

12. **因子预处理未集成到 Pipeline**: `factor_preprocess.py` 提供了完整的去极值→标准化→中性化→正交化流水线，但 `pipeline.py` 未调用。应在组合前自动执行。

13. **MLflow 未充分利用**: 仅在 Qlib 回测后记录指标。建议扩展到因子挖掘阶段（每轮 GP 进化的 Pareto 前沿指标、LLM 每轮 IC 分布等）。

14. **缺少数据质量检查**: 数据管道完成后无自动质量报告（缺失率、异常值比例、日期连续性等）。

15. **文档国际化**: 代码注释和日志混用中英文，建议统一为中文（面向国内团队）或英文（面向开源社区）。

16. **`vnpy` 策略未测试**: `mega_alpha_strategy.py` 导入了 vnpy 模块，但项目依赖中未声明 vnpy，且无法在无 vnpy 环境下运行。建议添加条件导入或独立的模拟模式。

---

## 十二、数据格式规范汇总

| 文件 | 格式 | Index | Columns | 说明 |
|------|------|-------|---------|------|
| `mega_alpha.parquet` | Parquet | datetime (DatetimeIndex) | stock codes | Mega-Alpha 信号分数 |
| `pred.pkl` | Pickle | MultiIndex (datetime, instrument) | score | Qlib 格式预测 |
| `{fid}.parquet` (zoo) | Parquet | datetime | stock codes | 单因子值矩阵 |
| `{fid}_ic.parquet` (zoo) | Parquet | datetime | rank_ic | 逐日 Rank IC |
| `nav_*.parquet` | Parquet | datetime | nav | 策略净值序列 |
| `registry.json` | JSON | - | - | 因子元数据列表 |
| `strategy_lab_results.json` | JSON | - | - | 策略排行榜 |
| `*.day.bin` (Qlib) | Binary | - | - | 4B header + float32[] |
