#!/usr/bin/env python3
"""
Portfolio Optimizer: HRP + Alpha Tilt
Mega-Alpha -> target_weights
"""
import numpy as np
import pandas as pd

try:
    import riskfolio as rp
    HAS_RISKFOLIO = True
except ImportError:
    HAS_RISKFOLIO = False
    print('警告: riskfolio-lib 未安装，将用等权回退')

DEFAULT_CONFIG = {
    'top_n': 30,
    'max_single_weight': 0.10,
    'max_industry_weight': 0.30,
    'min_stocks': 10,
    'alpha_tilt_strength': 0.3,
    'lookback_cov': 252,
}


class PortfolioOptimizer:
    def __init__(self, config: dict = None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}

    def _hrp_weights(self, returns: pd.DataFrame) -> pd.Series:
        """HRP 权重，失败时回退等权"""
        if not HAS_RISKFOLIO or len(returns) < 30:
            n = returns.shape[1]
            return pd.Series(1.0 / n, index=returns.columns)
        try:
            port = rp.Portfolio(returns=returns)
            port.assets_stats(method_mu='hist', method_cov='ledoit')
            w = port.optimization(
                model='HRP',
                codependence='pearson',
                rm='MV',
                rf=0.02 / 252,
                linkage='ward',
                leaf_order=True,
            )
            if w is None or w.empty:
                raise ValueError('HRP returned empty')
            return w['weights']
        except Exception as e:
            print(f'  HRP 失败({e})，回退等权')
            n = returns.shape[1]
            return pd.Series(1.0 / n, index=returns.columns)

    def _apply_constraints(self, weights: pd.Series,
                            industry_map: dict = None) -> pd.Series:
        """迭代裁剪直到满足约束"""
        for _ in range(30):
            changed = False
            cap = self.config['max_single_weight']
            over = weights[weights > cap]
            if len(over) > 0:
                weights[over.index] = cap
                weights = weights / weights.sum()
                changed = True
            if industry_map:
                ind_cap = self.config['max_industry_weight']
                industries = {}
                for s, ind in industry_map.items():
                    if s in weights.index:
                        industries.setdefault(ind, []).append(s)
                for ind, stocks in industries.items():
                    iw = weights[stocks].sum()
                    if iw > ind_cap:
                        scale = ind_cap / iw
                        weights[stocks] *= scale
                        changed = True
                if changed:
                    weights = weights / weights.sum()
            if not changed:
                break
        return weights

    def optimize(self,
                 mega_alpha: pd.Series,
                 return_history: pd.DataFrame,
                 industry_map: dict = None) -> pd.Series:
        """
        返回: pd.Series(index=stocks, values=weights), 权重和=1
        """
        valid_alpha = mega_alpha.dropna()
        top_stocks = valid_alpha.nlargest(self.config['top_n']).index.tolist()
        if len(top_stocks) < self.config['min_stocks']:
            n = len(top_stocks)
            return pd.Series(1.0 / n, index=top_stocks) if n > 0 else pd.Series(dtype=float)

        avail = [s for s in top_stocks if s in return_history.columns]
        if not avail:
            return pd.Series(1.0 / len(top_stocks), index=top_stocks)

        returns = return_history[avail].dropna(axis=1, how='any')
        returns = returns.iloc[-self.config['lookback_cov']:]
        if returns.shape[1] < self.config['min_stocks']:
            avail = top_stocks
            returns = pd.DataFrame(index=return_history.index[-60:], columns=avail)

        # HRP
        weights = self._hrp_weights(returns)
        weights = weights.reindex(top_stocks).fillna(0)
        weights = weights / (weights.sum() + 1e-10)

        # Alpha tilt
        alpha_sub = valid_alpha.reindex(weights.index).fillna(0)
        alpha_rank = alpha_sub.rank(pct=True)
        tilt = self.config['alpha_tilt_strength']
        weights = (1 - tilt) * weights + tilt * alpha_rank
        weights = weights / weights.sum()

        # Constraints
        weights = self._apply_constraints(weights, industry_map)
        return weights

    def optimize_from_mega_alpha_df(self,
                                    mega_alpha_df: pd.DataFrame,
                                    return_history: pd.DataFrame,
                                    rebalance_dates: list = None,
                                    industry_map: dict = None) -> pd.DataFrame:
        """
        对多个日期批量优化，返回 DataFrame(date x stocks)
        rebalance_dates: 再平衡日期列表（月频）
        """
        if rebalance_dates is None:
            # 默认月末再平衡
            rebalance_dates = mega_alpha_df.resample('ME').last().index.tolist()

        all_weights = []
        for date in rebalance_dates:
            ts = pd.Timestamp(date)
            if ts not in mega_alpha_df.index:
                # 找最近的一天
                avail = mega_alpha_df.index[mega_alpha_df.index <= ts]
                if len(avail) == 0:
                    continue
                ts = avail[-1]
            alpha_day = mega_alpha_df.loc[ts]
            hist = return_history[return_history.index < ts]
            w = self.optimize(alpha_day, hist, industry_map)
            w.name = ts
            all_weights.append(w)

        if not all_weights:
            return pd.DataFrame()
        result = pd.DataFrame(all_weights).fillna(0)
        result.index.name = 'date'
        print(f'组合优化完成: {len(result)} 个再平衡日期')
        return result


if __name__ == '__main__':
    print('PortfolioOptimizer module loaded OK')
    print(f'  Riskfolio-Lib: {"OK" if HAS_RISKFOLIO else "未安装"}')
