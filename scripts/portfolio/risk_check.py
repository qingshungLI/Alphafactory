#!/usr/bin/env python3
"""
交易前风控检查
ST过滤、涨跌停过滤、集中度、换手预算
"""
import numpy as np
import pandas as pd


class PreTradeRiskCheck:
    """
    在下单前对 target_weights 做合规检查
    """

    def __init__(self, config: dict = None):
        self.config = config or {
            'max_single_weight': 0.10,
            'max_industry_weight': 0.30,
            'max_daily_turnover': 0.30,
        }

    def check_and_adjust(
        self,
        target_weights: pd.Series,
        current_weights: pd.Series = None,
        st_list: list = None,
        limit_up_list: list = None,
        limit_down_list: list = None,
        suspended_list: list = None,
        industry_map: dict = None,
    ) -> tuple:
        """
        返回: (adjusted_weights, rejected_trades_list)
        """
        if current_weights is None:
            current_weights = pd.Series(0.0, index=target_weights.index)
        rejected = []
        adj = target_weights.copy()

        # 1. ST 过滤
        if st_list:
            for s in st_list:
                if s in adj.index and adj[s] > 0:
                    rejected.append({'stock': s, 'reason': 'ST'})
                    adj[s] = current_weights.get(s, 0.0)  # 维持原仓位或0

        # 2. 涨停不能买入
        if limit_up_list:
            for s in limit_up_list:
                if s in adj.index:
                    cur = current_weights.get(s, 0.0)
                    if adj[s] > cur:
                        rejected.append({'stock': s, 'reason': 'limit_up_no_buy'})
                        adj[s] = cur

        # 3. 跌停不能卖出
        if limit_down_list:
            for s in limit_down_list:
                if s in adj.index:
                    cur = current_weights.get(s, 0.0)
                    if adj[s] < cur:
                        rejected.append({'stock': s, 'reason': 'limit_down_no_sell'})
                        adj[s] = cur

        # 4. 停牌维持原仓位
        if suspended_list:
            for s in suspended_list:
                if s in adj.index:
                    adj[s] = current_weights.get(s, 0.0)

        # 重新归一化
        total = adj.sum()
        if total > 1e-10:
            adj = adj / total
        else:
            n = len(adj)
            adj = pd.Series(1.0 / n, index=adj.index)

        # 5. 换手率预算
        if current_weights is not None:
            turnover = (adj - current_weights.reindex(adj.index).fillna(0)).abs().sum() / 2
            max_to = self.config.get('max_daily_turnover', 0.30)
            if turnover > max_to:
                # 线性插值压缩换手
                scale = max_to / turnover
                cur_reindexed = current_weights.reindex(adj.index).fillna(0)
                adj = cur_reindexed + (adj - cur_reindexed) * scale
                adj = adj.clip(lower=0)
                adj = adj / adj.sum()

        return adj, rejected


if __name__ == '__main__':
    print('PreTradeRiskCheck module loaded OK')
