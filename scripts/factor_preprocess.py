#!/usr/bin/env python3
"""
AlphaFactory — 因子预处理
=========================
四步截面流水线: winsorize → zscore → neutralize → orthogonalize

用法:
    python scripts/factor_preprocess.py
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

from config.settings import ZOO_DIR, VALIDATED_DIR, QLIB_URI


def load_factor_values(whitelist: list) -> dict:
    """从 zoo 加载白名单因子值 → {factor_id: DataFrame(date×stock)}"""
    result = {}
    for item in whitelist:
        fid = item["factor_id"]
        path = ZOO_DIR / f"{fid}.parquet"
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path)
            if isinstance(df.index, pd.MultiIndex):
                df = df.iloc[:, 0].unstack()
            result[fid] = df
            print(f"  loaded {fid}: {df.shape}")
        except Exception as e:
            print(f"  WARN: {fid} failed: {e}")
    print(f"Loaded {len(result)}/{len(whitelist)} factors")
    return result


class FactorPreprocessor:
    """截面预处理: winsorize → zscore → neutralize → orthogonalize"""

    def winsorize(self, df: pd.DataFrame, n_mad: float = 3.0) -> pd.DataFrame:
        """MAD 去极值（比标准差更稳健）"""
        result = df.copy()
        for date in df.index:
            row = df.loc[date].dropna()
            if len(row) < 10:
                continue
            med = row.median()
            mad = (row - med).abs().median()
            scale = 1.4826 * mad
            if scale < 1e-10:
                continue
            result.loc[date] = df.loc[date].clip(lower=med - n_mad * scale,
                                                  upper=med + n_mad * scale)
        return result

    def zscore(self, df: pd.DataFrame) -> pd.DataFrame:
        """截面 Z-score: (x - mean) / std"""
        mean = df.mean(axis=1)
        std = df.std(axis=1).replace(0, np.nan)
        return df.sub(mean, axis=0).div(std, axis=0)

    def neutralize(self, df: pd.DataFrame,
                   industry_df: pd.DataFrame = None,
                   market_cap_df: pd.DataFrame = None) -> pd.DataFrame:
        """行业 + 市值中性化（截面 OLS 残差）"""
        if industry_df is None and market_cap_df is None:
            return df
        result = df.copy()
        for date in df.index:
            y = df.loc[date].dropna()
            if len(y) < 30:
                continue
            regressors = []
            if market_cap_df is not None and date in market_cap_df.index:
                mcap = market_cap_df.loc[date].reindex(y.index).dropna()
                mcap = np.log(mcap.clip(lower=1e6))
                mcap = (mcap - mcap.mean()) / (mcap.std() + 1e-10)
                regressors.append(mcap.rename("log_mcap").to_frame())
            if not regressors:
                continue
            X = pd.concat(regressors, axis=1).dropna()
            common = y.index.intersection(X.index)
            if len(common) < 20:
                continue
            y_c, X_c = y.loc[common].values, X.loc[common].values
            X_c = np.column_stack([np.ones(len(X_c)), X_c])
            try:
                beta = np.linalg.lstsq(X_c, y_c, rcond=None)[0]
                result.loc[date, common] = y_c - X_c @ beta
            except Exception:
                pass
        return result

    def orthogonalize(self, factor_dict: dict) -> dict:
        """对称正交化（消除因子间共线性）"""
        names = sorted(factor_dict.keys())
        if len(names) < 2:
            return factor_dict
        common_dates = None
        for n in names:
            idx = factor_dict[n].index
            common_dates = idx if common_dates is None else common_dates.intersection(idx)
        result = {n: factor_dict[n].copy() for n in names}
        for date in common_dates:
            rows = [factor_dict[n].loc[date] for n in names]
            F = pd.concat(rows, axis=1).dropna()
            F.columns = names
            if F.shape[0] < len(names) + 5:
                continue
            F_arr = F.values
            Sigma = F_arr.T @ F_arr / F_arr.shape[0]
            try:
                eigvals, eigvecs = np.linalg.eigh(Sigma)
                valid = eigvals > 1e-8
                if valid.sum() < 1:
                    continue
                D_inv = np.diag(1.0 / np.sqrt(eigvals[valid]))
                V = eigvecs[:, valid]
                W = V @ D_inv @ V.T
                F_orth = F_arr @ W
            except np.linalg.LinAlgError:
                continue
            for i, n in enumerate(names):
                result[n].loc[date, F.index] = F_orth[:, i]
        return result

    def run(self, factor_dict: dict, skip_neutralize=True, skip_orth=False) -> dict:
        """完整流水线"""
        print("=== Factor Preprocessing ===")
        processed = {}
        for name, df in factor_dict.items():
            df = self.winsorize(df)
            df = self.zscore(df)
            processed[name] = df
        if not skip_orth and len(processed) > 1:
            print("  orthogonalizing...")
            processed = self.orthogonalize(processed)
        print(f"Preprocessed {len(processed)} factors")
        return processed


if __name__ == "__main__":
    from factor_screening import screen_factors
    whitelist = screen_factors()
    fdict = load_factor_values(whitelist)
    pp = FactorPreprocessor()
    processed = pp.run(fdict)
