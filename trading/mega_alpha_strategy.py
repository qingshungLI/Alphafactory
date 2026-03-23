#!/usr/bin/env python3
"""
AlphaFactory CTA Strategy for vnpy
作用: 读取 Mega-Alpha 信号，月末再平衡，Top30 等权持仓
用法: 在 vnpy CTA 引擎中加载此策略
"""
from vnpy_ctastrategy import CtaTemplate, BarData, TickData, TradeData, OrderData
from vnpy.trader.object import BarData, Direction, Offset, Exchange
from vnpy.trader.constant import Interval
from datetime import datetime, date
from pathlib import Path
import pandas as pd
import json
import numpy as np

# Path config: override via ALPHAFACTORY_ROOT env var
import os as _os
BASE = Path(_os.environ.get('ALPHAFACTORY_ROOT', '/dev/shm/alphafactory'))
VALIDATED = BASE / 'factors/validated'


class MegaAlphaStrategy(CtaTemplate):
    """
    Mega-Alpha 月度再平衡策略
    - 读取 pred.pkl 中的因子得分
    - 月末最后一个交易日换仓
    - 持仓 Top30，等权
    - 单边手续费 0.15%
    """
    author = 'AlphaFactory'
    top_n = 30
    cost_rate = 0.0015

    parameters = ['top_n', 'cost_rate']
    variables = ['last_rebalance_month', 'portfolio']

    def __init__(self, cta_engine, strategy_name, vt_symbol, setting):
        super().__init__(cta_engine, strategy_name, vt_symbol, setting)
        self.last_rebalance_month = None
        self.portfolio = []
        self.pred = None
        self._load_pred()

    def _load_pred(self):
        pred_path = VALIDATED / 'pred.pkl'
        if pred_path.exists():
            try:
                self.pred = pd.read_pickle(pred_path)
                self.write_log('Loaded pred.pkl: %d rows' % len(self.pred))
            except Exception as e:
                self.write_log('Failed to load pred.pkl: %s' % str(e))

    def on_init(self):
        self.write_log('MegaAlphaStrategy initialized')
        self.load_bar(10)

    def on_start(self):
        self.write_log('MegaAlphaStrategy started')

    def on_stop(self):
        self.write_log('MegaAlphaStrategy stopped')

    def on_bar(self, bar: BarData):
        current_date = bar.datetime.date()
        current_month = (current_date.year, current_date.month)
        if current_month == self.last_rebalance_month:
            return
        # Check if it's the last trading day of the month
        # (simplified: rebalance on first bar of new month)
        if self.last_rebalance_month is not None:
            self._rebalance(current_date)
        self.last_rebalance_month = current_month

    def _rebalance(self, current_date):
        if self.pred is None:
            self.write_log('No pred data, skip rebalance')
            return
        try:
            ts = pd.Timestamp(current_date)
            available_dates = self.pred.index.get_level_values('datetime').unique()
            close_dates = available_dates[available_dates <= ts]
            if len(close_dates) == 0:
                return
            last_date = close_dates[-1]
            scores = self.pred.xs(last_date, level='datetime') if 'datetime' in self.pred.index.names else self.pred
            if hasattr(scores, 'sort_values'):
                top_stocks = scores.nlargest(self.top_n).index.tolist()
            else:
                top_stocks = []
            self.portfolio = top_stocks
            self.write_log('Rebalanced: %d stocks on %s' % (len(top_stocks), last_date))
            self.write_log('Top 5: %s' % str(top_stocks[:5]))
        except Exception as e:
            self.write_log('Rebalance error: %s' % str(e))

    def on_tick(self, tick: TickData):
        pass

    def on_trade(self, trade: TradeData):
        self.write_log('Trade: %s %s %s @ %.2f x %d' % (
            trade.vt_symbol, trade.direction, trade.offset,
            trade.price, trade.volume))

    def on_order(self, order: OrderData):
        pass
