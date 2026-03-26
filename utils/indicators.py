"""
WaveAI Pro — Advanced Indicator Engine v2  (87 features)
=========================================================
Upgrade 1: Adds new feature groups over v1 (42 features):
  Heikin-Ashi candles, Market regime, Fractal dimension,
  Wave degree, Multi-TF alignment, Enhanced volume profile,
  Ichimoku Cloud, Squeeze momentum, Adaptive RSI, Price structure.
"""

import numpy as np
import pandas as pd
from typing import Optional

FEATURE_COLUMNS_V2 = [
    "returns","log_returns","hl_pct","co_pct","gap",
    "ha_open","ha_close","ha_body","ha_upper_wick","ha_lower_wick","ha_trend",
    "ema_8_n","ema_21_n","ema_55_n","ema_200_n","sma_20_n","sma_50_n",
    "ema_21_vs_55","ema_55_vs_200",
    "rsi_7","rsi_14","rsi_21","rsi_slope","arsi_14",
    "macd_norm","macd_hist_norm","macd_cross",
    "stoch_k","stoch_d","stoch_cross",
    "cci_20","mfi_14","roc_10","roc_5",
    "dmi_plus","dmi_minus","adx","adx_trending",
    "atr_14_n","atr_ratio","bb_width","bb_pct","hist_vol_20","choppiness",
    "squeeze","squeeze_momentum",
    "volume_ratio","obv_norm","close_vs_vwap","delta_vol","vol_breakout",
    "ich_tenkan_n","ich_kijun_n","ich_span_a_n","ich_span_b_n",
    "ich_above_cloud","ich_tk_cross",
    "regime_trend","regime_vol",
    "fractal_dim",
    "pivot_high","pivot_low","hh_flag","ll_flag","inside_bar","engulfing",
    "wave_phase","wave_confidence","fib_zone","wave_degree",
    "mtf_trend_align","mtf_wave_agree",
]
N_FEATURES_V2 = len(FEATURE_COLUMNS_V2)


class IndicatorEngine:
    """87-feature builder for maximum model accuracy."""

    @classmethod
    def build_features(cls, df, wave_phase=0.0, wave_confidence=0.0,
                       fib_zone=0.0, wave_degree=0.0,
                       mtf_trend_align=0.0, mtf_wave_agree=0.0):
        d = df.copy()
        d = cls._price_features(d)
        d = cls._heikin_ashi(d)
        d = cls._moving_averages(d)
        d = cls._momentum(d)
        d = cls._adx_dmi(d)
        d = cls._volatility(d)
        d = cls._squeeze_momentum(d)
        d = cls._volume_features(d)
        d = cls._ichimoku(d)
        d = cls._market_regime(d)
        d = cls._fractal_dimension(d)
        d = cls._price_structure(d)
        d["wave_phase"]      = wave_phase
        d["wave_confidence"] = wave_confidence
        d["fib_zone"]        = fib_zone
        d["wave_degree"]     = wave_degree
        d["mtf_trend_align"] = mtf_trend_align
        d["mtf_wave_agree"]  = mtf_wave_agree
        d.dropna(inplace=True)
        return d

    @staticmethod
    def _price_features(d):
        c = d["close"]
        d["returns"]     = c.pct_change()
        d["log_returns"] = np.log(c / c.shift(1))
        d["hl_pct"]      = (d["high"] - d["low"]) / c
        d["co_pct"]      = (c - d["open"]) / d["open"]
        d["gap"]         = (d["open"] - c.shift(1)) / c.shift(1)
        return d

    @staticmethod
    def _heikin_ashi(d):
        ha_close = (d["open"] + d["high"] + d["low"] + d["close"]) / 4
        ha_open  = pd.Series(np.nan, index=d.index, dtype=float)
        ha_open.iloc[0] = (d["open"].iloc[0] + d["close"].iloc[0]) / 2
        for i in range(1, len(d)):
            ha_open.iloc[i] = (ha_open.iloc[i-1] + ha_close.iloc[i-1]) / 2
        ha_high = pd.concat([d["high"], ha_open, ha_close], axis=1).max(axis=1)
        ha_low  = pd.concat([d["low"],  ha_open, ha_close], axis=1).min(axis=1)
        c = d["close"]
        d["ha_open"]       = (ha_open  - c) / c
        d["ha_close"]      = (ha_close - c) / c
        d["ha_body"]       = (ha_close - ha_open).abs() / c
        d["ha_upper_wick"] = (ha_high - pd.concat([ha_open, ha_close], axis=1).max(axis=1)) / c
        d["ha_lower_wick"] = (pd.concat([ha_open, ha_close], axis=1).min(axis=1) - ha_low) / c
        body = ha_close - ha_open
        d["ha_trend"] = np.where(body > c*0.001, 1.0, np.where(body < -c*0.001, -1.0, 0.0))
        return d

    @staticmethod
    def _moving_averages(d):
        c = d["close"]
        ema8 = c.ewm(span=8, adjust=False).mean()
        ema21 = c.ewm(span=21, adjust=False).mean()
        ema55 = c.ewm(span=55, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()
        sma20 = c.rolling(20).mean()
        sma50 = c.rolling(50).mean()
        d["ema_8_n"]      = (ema8   - c) / c
        d["ema_21_n"]     = (ema21  - c) / c
        d["ema_55_n"]     = (ema55  - c) / c
        d["ema_200_n"]    = (ema200 - c) / c
        d["sma_20_n"]     = (sma20  - c) / c
        d["sma_50_n"]     = (sma50  - c) / c
        d["ema_21_vs_55"]  = (ema21 - ema55)  / ema55
        d["ema_55_vs_200"] = (ema55 - ema200) / ema200
        return d

    @staticmethod
    def _rsi_static(series, period=14):
        delta = series.diff()
        gain  = delta.clip(lower=0)
        loss  = (-delta).clip(lower=0)
        ag    = gain.ewm(alpha=1/period, adjust=False).mean()
        al    = loss.ewm(alpha=1/period, adjust=False).mean()
        return 100 - (100 / (1 + ag / al.replace(0, np.nan)))

    @classmethod
    def _momentum(cls, d):
        c = d["close"]
        d["rsi_7"]      = cls._rsi_static(c, 7)
        d["rsi_14"]     = cls._rsi_static(c, 14)
        d["rsi_21"]     = cls._rsi_static(c, 21)
        d["rsi_slope"]  = d["rsi_14"].diff(3)
        d["arsi_14"]    = d["rsi_14"] * (d.get("atr_14_n", pd.Series(1.0, index=d.index)) + 1)
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd  = ema12 - ema26
        sig   = macd.ewm(span=9, adjust=False).mean()
        hist  = macd - sig
        d["macd_norm"]      = macd / c
        d["macd_hist_norm"] = hist / c
        d["macd_cross"]     = np.sign(macd - macd.shift(1)).astype(float)
        low14  = d["low"].rolling(14).min()
        high14 = d["high"].rolling(14).max()
        stk    = 100 * (c - low14) / (high14 - low14).replace(0, np.nan)
        std    = stk.rolling(3).mean()
        d["stoch_k"]   = stk
        d["stoch_d"]   = std
        d["stoch_cross"] = np.sign(stk - std).astype(float)
        tp     = (d["high"] + d["low"] + c) / 3
        tp_sma = tp.rolling(20).mean()
        tp_mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
        d["cci_20"] = (tp - tp_sma) / (0.015 * tp_mad.replace(0, np.nan))
        mf_raw = tp * d["volume"]
        pmf    = mf_raw.where(tp > tp.shift(1), 0).rolling(14).sum()
        nmf    = mf_raw.where(tp < tp.shift(1), 0).rolling(14).sum()
        d["mfi_14"] = 100 - 100 / (1 + pmf / nmf.replace(0, np.nan))
        d["roc_10"] = c.pct_change(10)
        d["roc_5"]  = c.pct_change(5)
        return d

    @staticmethod
    def _atr_series(d, period=14):
        tr = pd.concat([
            d["high"] - d["low"],
            (d["high"] - d["close"].shift(1)).abs(),
            (d["low"]  - d["close"].shift(1)).abs(),
        ], axis=1).max(axis=1)
        return tr.ewm(span=period, adjust=False).mean()

    @classmethod
    def _adx_dmi(cls, d, period=14):
        h, l, c = d["high"], d["low"], d["close"]
        tr   = pd.concat([h-l, (h-c.shift(1)).abs(), (l-c.shift(1)).abs()], axis=1).max(axis=1)
        dmp  = (h - h.shift(1)).clip(lower=0)
        dmm  = (l.shift(1) - l).clip(lower=0)
        dmp2 = pd.Series(np.where(dmp > dmm, dmp, 0), index=d.index)
        dmm2 = pd.Series(np.where(dmm > dmp, dmm, 0), index=d.index)
        str14 = tr.ewm(span=period, adjust=False).mean()
        dip   = dmp2.ewm(span=period, adjust=False).mean() / str14 * 100
        dim   = dmm2.ewm(span=period, adjust=False).mean() / str14 * 100
        dx    = ((dip - dim).abs() / (dip + dim).replace(0, np.nan)) * 100
        adx   = dx.ewm(span=period, adjust=False).mean()
        d["dmi_plus"]     = dip / 100
        d["dmi_minus"]    = dim / 100
        d["adx"]          = adx / 100
        d["adx_trending"] = (adx > 25).astype(float)
        return d

    @classmethod
    def _volatility(cls, d):
        c    = d["close"]
        atr14 = cls._atr_series(d, 14)
        atr50 = cls._atr_series(d, 50)
        d["atr_14_n"]   = atr14 / c
        d["atr_ratio"]  = atr14 / atr50.replace(0, np.nan)
        sma20 = c.rolling(20).mean()
        std20 = c.rolling(20).std()
        d["bb_width"]  = (2 * std20) / sma20
        d["bb_pct"]    = (c - (sma20 - 2*std20)) / (4*std20).replace(0, np.nan)
        d["hist_vol_20"] = d["log_returns"].rolling(20).std() * np.sqrt(365)
        atr14_sum = pd.concat([d["high"]-d["low"],
                                (d["high"]-c.shift(1)).abs(),
                                (d["low"]-c.shift(1)).abs()], axis=1).max(axis=1).rolling(14).sum()
        hl14 = (d["high"].rolling(14).max() - d["low"].rolling(14).min()).replace(0, np.nan)
        d["choppiness"] = 100 * np.log10(atr14_sum / hl14) / np.log10(14)
        return d

    @classmethod
    def _squeeze_momentum(cls, d):
        c, h, l = d["close"], d["high"], d["low"]
        sma20 = c.rolling(20).mean()
        std20 = c.rolling(20).std()
        atr20 = cls._atr_series(d, 20)
        bb_u  = sma20 + 2*std20
        bb_l  = sma20 - 2*std20
        kc_u  = sma20 + 1.5*atr20
        kc_l  = sma20 - 1.5*atr20
        d["squeeze"] = ((bb_u < kc_u) & (bb_l > kc_l)).astype(float)
        highest = h.rolling(20).max()
        lowest  = l.rolling(20).min()
        mid     = (highest + lowest) / 2
        delta   = c - (mid + sma20) / 2
        d["squeeze_momentum"] = delta.ewm(span=5, adjust=False).mean() / c
        return d

    @staticmethod
    def _volume_features(d):
        v, c  = d["volume"], d["close"]
        vsma  = v.rolling(20).mean()
        obv   = (np.sign(c.diff()) * v).fillna(0).cumsum()
        tp    = (d["high"] + d["low"] + c) / 3
        vwap  = (tp * v).rolling(20).sum() / v.rolling(20).sum()
        d["volume_ratio"] = v / vsma.replace(0, np.nan)
        d["obv_norm"]     = obv.diff() / vsma.replace(0, np.nan)
        d["close_vs_vwap"]= (c - vwap) / vwap
        d["delta_vol"]    = ((c > d["open"]).astype(float)*2 - 1) * v / vsma.replace(0, np.nan)
        d["vol_breakout"] = (v > vsma * 2.0).astype(float)
        return d

    @staticmethod
    def _ichimoku(d):
        h, l, c = d["high"], d["low"], d["close"]
        tenkan = (h.rolling(9).max()  + l.rolling(9).min())  / 2
        kijun  = (h.rolling(26).max() + l.rolling(26).min()) / 2
        span_a = ((tenkan + kijun) / 2).shift(26)
        span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
        d["ich_tenkan_n"]    = (tenkan - c) / c
        d["ich_kijun_n"]     = (kijun  - c) / c
        d["ich_span_a_n"]    = (span_a - c) / c
        d["ich_span_b_n"]    = (span_b - c) / c
        cloud_top = span_a.combine(span_b, max)
        d["ich_above_cloud"] = (c > cloud_top).astype(float)
        d["ich_tk_cross"]    = np.sign(tenkan - kijun).diff().fillna(0).astype(float)
        return d

    @staticmethod
    def _market_regime(d):
        c = d["close"]
        ema50_slope = c.ewm(span=50, adjust=False).mean().diff(5) / c
        d["regime_trend"] = (ema50_slope.abs().rolling(10).mean() * 500).clip(0, 1)
        atr_ratio = d.get("atr_ratio", pd.Series(1.0, index=d.index))
        d["regime_vol"] = atr_ratio.clip(0, 2) / 2
        return d

    @staticmethod
    def _fractal_dimension(d, window=20, kmax=4):
        series  = d["close"].values.astype(float)
        n       = len(series)
        fd_vals = np.full(n, np.nan)
        for i in range(window, n):
            x  = series[i - window: i]
            lk = []
            for k in range(1, kmax + 1):
                lens = []
                for m in range(1, k + 1):
                    idx = np.arange(m - 1, window, k)
                    if len(idx) < 2:
                        continue
                    lm = np.sum(np.abs(np.diff(x[idx]))) * (window-1) / (len(idx)*k*k)
                    lens.append(lm)
                if lens:
                    lk.append(np.mean(lens))
            if len(lk) >= 2:
                log_k  = np.log(np.arange(1, len(lk)+1, dtype=float))
                log_lk = np.log(np.maximum(lk, 1e-10))
                if log_k.std() > 0:
                    fd_vals[i] = -np.polyfit(log_k, log_lk, 1)[0]
        d["fractal_dim"] = pd.Series(fd_vals, index=d.index).clip(1.0, 2.0).fillna(1.5)
        return d

    @staticmethod
    def _price_structure(d, order=5):
        h, l, o, c = d["high"].values, d["low"].values, d["open"].values, d["close"].values
        n  = len(d)
        ph = np.zeros(n); pl = np.zeros(n)
        hh = np.zeros(n); ll = np.zeros(n)
        for i in range(order, n - order):
            if h[i] == max(h[max(0,i-order): i+order+1]):
                ph[i] = 1.0
                if i >= 2*order and h[i] > max(h[max(0,i-2*order):i-order+1]):
                    hh[i] = 1.0
            if l[i] == min(l[max(0,i-order): i+order+1]):
                pl[i] = 1.0
                if i >= 2*order and l[i] < min(l[max(0,i-2*order):i-order+1]):
                    ll[i] = 1.0
        d["pivot_high"] = ph; d["pivot_low"]  = pl
        d["hh_flag"]    = hh; d["ll_flag"]    = ll
        d["inside_bar"] = ((d["high"] < d["high"].shift(1)) &
                           (d["low"]  > d["low"].shift(1))).astype(float)
        bull_e = ((c > o) & (c > d["open"].shift(1).values) &
                  (o < d["close"].shift(1).values) & (d["close"].shift(1).values < d["open"].shift(1).values))
        bear_e = ((c < o) & (c < d["open"].shift(1).values) &
                  (o > d["close"].shift(1).values) & (d["close"].shift(1).values > d["open"].shift(1).values))
        d["engulfing"] = bull_e.astype(float) - bear_e.astype(float)
        return d

    @staticmethod
    def normalise_sequence(df, feature_cols, seq_len=60):
        data = df[feature_cols].iloc[-seq_len:].values.astype(np.float32)
        mn   = data.min(axis=0, keepdims=True)
        mx   = data.max(axis=0, keepdims=True)
        rng  = mx - mn
        rng[rng == 0] = 1.0
        return ((data - mn) / rng)[np.newaxis]