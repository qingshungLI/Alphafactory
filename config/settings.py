"""
AlphaFactory — 全局配置中心 (v2.0)
====================================
所有路径、参数集中管理，消除散落在各文件中的硬编码。
本地开发时设置环境变量 ALPHAFACTORY_ROOT 即可切换路径。

用法:
    from config.settings import cfg
    print(cfg.ZOO_DIR)
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. 根目录（优先读环境变量，默认服务器路径）
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(
    os.environ.get("ALPHAFACTORY_ROOT", "/dev/shm/alphafactory")
)

# ---------------------------------------------------------------------------
# 2. 目录树
# ---------------------------------------------------------------------------
DATA_DIR        = PROJECT_ROOT / "data"
QLIB_URI        = DATA_DIR / "qlib_binary"
RAW_DIR         = DATA_DIR / "raw"
CACHE_DIR       = DATA_DIR / "cache"
CSV_DIR         = CACHE_DIR / "per_stock_csv"

FACTORS_DIR     = PROJECT_ROOT / "factors"
ZOO_DIR         = FACTORS_DIR / "zoo"
VALIDATED_DIR   = FACTORS_DIR / "validated"
CHANNEL_A_DIR   = FACTORS_DIR / "channel_a"
CHANNEL_B_DIR   = FACTORS_DIR / "channel_b"
CHANNEL_C_DIR   = FACTORS_DIR / "channel_c"
CHANNEL_D_DIR   = FACTORS_DIR / "channel_d"
CHANNEL_E_DIR   = FACTORS_DIR / "channel_e"   # 交互因子

LOGS_DIR        = PROJECT_ROOT / "logs"
TRADING_DIR     = PROJECT_ROOT / "trading"
CONFIG_DIR      = PROJECT_ROOT / "config"
ENV_FILE        = PROJECT_ROOT / ".env"

# 外部源码目录
REPOS_DIR       = PROJECT_ROOT / "repos"
ALPHAGEN_DIR    = PROJECT_ROOT / "alphagen_rl"

# ---------------------------------------------------------------------------
# 3. 筛选参数
# ---------------------------------------------------------------------------
SCREEN_MIN_ABS_IC   = 0.008
SCREEN_MIN_ABS_ICIR = 0.02
SCREEN_MAX_DECAY    = 0.50
SCREEN_CORR_THRESH  = 0.70

# ---------------------------------------------------------------------------
# 4. 回测参数
# ---------------------------------------------------------------------------
BACKTEST_TOP_N      = 30
BACKTEST_COST_RATE  = 0.0015   # 单边手续费
BACKTEST_START      = "2021-05-01"
BACKTEST_END        = "2025-12-30"

# ---------------------------------------------------------------------------
# 5. 衰减监控参数
# ---------------------------------------------------------------------------
DECAY_WINDOW        = 60       # 滚动 Sharpe 窗口（交易日）
DECAY_THRESHOLD     = 0.15     # 触发重挖的阈值
DECAY_COOLDOWN      = 30       # 触发后冷却天数

# ---------------------------------------------------------------------------
# 6. Kelly 仓位
# ---------------------------------------------------------------------------
KELLY_HALF          = 0.5
KELLY_FULL          = 1.0

# ---------------------------------------------------------------------------
# 7. IC 评估参数
# ---------------------------------------------------------------------------
IC_TRAIN_START      = "2016-06-01"
IC_TRAIN_END        = "2021-12-31"
IC_TEST_START       = "2022-01-01"
IC_TEST_END         = "2024-12-31"

# ---------------------------------------------------------------------------
# 8. 创新模块参数
# ---------------------------------------------------------------------------
# 因子交互
INTERACTION_TOP_K       = 20     # 参与交互扫描的 top 因子数
INTERACTION_MIN_IMPROVE = 0.001  # 最小增量 IC 提升

# 区制感知
REGIME_LOOKBACK         = 60     # 区制检测窗口
REGIME_COLUMN           = "volatility"  # 使用哪个区制维度

# 拥挤度控制
CROWDING_PENALTY        = 0.3    # 拥挤惩罚系数
TURNOVER_PENALTY        = 0.2    # 换手惩罚系数

# ---------------------------------------------------------------------------
# 9. 自动创建必要目录
# ---------------------------------------------------------------------------
for _d in [ZOO_DIR, VALIDATED_DIR, LOGS_DIR, CACHE_DIR, CSV_DIR,
           CHANNEL_A_DIR, CHANNEL_B_DIR, CHANNEL_C_DIR,
           CHANNEL_D_DIR, CHANNEL_E_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 10. LLM / API 配置（从 .env 读取）
# ---------------------------------------------------------------------------
def load_env() -> dict:
    """解析 .env 文件，返回 {KEY: VALUE}。"""
    env = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip().strip("'\"")
    return env


# 便捷引用：直接 import cfg 即可访问所有常量
class _Cfg:
    """薄包装，使 cfg.XXX 可用。"""
    def __getattr__(self, name):
        return globals()[name]

cfg = _Cfg()
