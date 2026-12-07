from __future__ import annotations

import math
from typing import Any, Optional

from app.engine.market_feed import compute_macd_series, compute_sma_series
from app.engine.weak_to_strong import evaluate_weak_to_strong


def _round_opt(value: Optional[float], decimals: int = 2) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), decimals)


def _compute_rsi_series(closes: list[float], period: int = 14) -> Optional[float]:
    if len(closes) < period + 1:
        return None
    gains = 0.0
    losses = 0.0
    for idx in range(1, period + 1):
        diff = closes[idx] - closes[idx - 1]
        if diff >= 0:
            gains += diff
        else:
            losses += -diff
    avg_gain = gains / period
    avg_loss = losses / period
    for idx in range(period + 1, len(closes)):
        diff = closes[idx] - closes[idx - 1]
        g = diff if diff > 0 else 0.0
        l = -diff if diff < 0 else 0.0
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def compute_quant_factors(
    code: str,
    bars: list[dict[str, Any]],
    current_price: float = 0.0,
) -> dict[str, Any]:
    """Compute deterministic institutional technical & money-flow factors from daily OHLCV bars."""
    ordered = sorted(bars or [], key=lambda b: str(b.get("trade_date") or ""))
    if not ordered:
        return {
            "code": code,
            "bars_analyzed": 0,
            "sufficient_data": False,
            "trend_score": 50,
            "ma_alignment": "数据不足",
            "is_bullish_alignment": False,
        }

    closes = [float(b.get("close") or 0.0) for b in ordered]
    highs = [max(float(b.get("high") or 0.0), float(b.get("close") or 0.0)) for b in ordered]
    lows = [
        min(float(b.get("low") or 0.0), float(b.get("close") or 0.0))
        if float(b.get("low") or 0.0) > 0
        else float(b.get("close") or 0.0)
        for b in ordered
    ]
    vols = [max(0.0, float(b.get("volume") or 0.0)) for b in ordered]
    n = len(ordered)
    ref_price = current_price if current_price > 0 else closes[-1]

    # 1. Moving Averages & Alignment
    ma5_s = compute_sma_series(closes, 5, decimals=3)
    ma10_s = compute_sma_series(closes, 10, decimals=3)
    ma20_s = compute_sma_series(closes, 20, decimals=3)
    ma60_s = compute_sma_series(closes, 60, decimals=3)
    ma5 = ma5_s[-1]
    ma10 = ma10_s[-1]
    ma20 = ma20_s[-1]
    ma60 = ma60_s[-1]

    is_bullish = bool(ma5 and ma10 and ma20 and ma5 > ma10 > ma20)
    is_bearish = bool(ma5 and ma10 and ma20 and ma5 < ma10 < ma20)
    if is_bullish:
        ma_alignment = "多头排列 (MA5>MA10>MA20)"
    elif is_bearish:
        ma_alignment = "空头排列 (MA5<MA10<MA20)"
    elif ma5 and ma20 and ma5 > ma20:
        ma_alignment = "偏多交织 (MA5>MA20)"
    else:
        ma_alignment = "震荡整理"

    bias_ma5_pct = round(((ref_price - ma5) / ma5) * 100.0, 2) if ma5 and ma5 > 0 else None
    bias_ma20_pct = round(((ref_price - ma20) / ma20) * 100.0, 2) if ma20 and ma20 > 0 else None
    if bias_ma5_pct is None:
        bias_status = "待确认"
    elif bias_ma5_pct > 8.0:
        bias_status = "高位超买(>8%)"
    elif bias_ma5_pct > 5.0:
        bias_status = "警戒偏高(5~8%)"
    elif bias_ma5_pct >= -2.0:
        bias_status = "健康贴线(-2~5%)"
    else:
        bias_status = "超跌偏离(<-2%)"

    # 2. Bollinger Bands (20, 2)
    boll_upper = boll_mid = boll_lower = boll_pct_b = boll_bandwidth_pct = None
    prev_bandwidth = None
    boll_squeeze = False
    boll_squeeze_prior = False
    boll_squeeze_breakout = False
    if n >= 20:
        win20 = closes[-20:]
        mid = sum(win20) / 20.0
        var = sum((x - mid) ** 2 for x in win20) / 20.0
        std = math.sqrt(max(0.0, var))
        up = mid + 2.0 * std
        lo = max(0.01, mid - 2.0 * std)
        boll_upper = round(up, 2)
        boll_mid = round(mid, 2)
        boll_lower = round(lo, 2)
        band_span = up - lo
        boll_pct_b = round((ref_price - lo) / band_span, 3) if band_span > 1e-6 else 0.5
        boll_bandwidth_pct = round((band_span / mid) * 100.0, 2) if mid > 0 else 0.0
        boll_squeeze = boll_bandwidth_pct <= 7.0

        if n >= 21:
            p_win = closes[-21:-1]
            p_mid = sum(p_win) / 20.0
            p_std = math.sqrt(max(0.0, sum((x - p_mid) ** 2 for x in p_win) / 20.0))
            prev_bandwidth = round(((4.0 * p_std) / p_mid) * 100.0, 2) if p_mid > 0 else 0.0
            boll_squeeze_prior = prev_bandwidth <= 7.5
            boll_squeeze_breakout = boll_squeeze_prior and ref_price > (p_mid + 2.0 * p_std)

    # 3. Donchian Channels (prior N bars to avoid lookahead bias)
    donchian_high_20 = round(max(highs[-21:-1]), 2) if n >= 21 else round(max(highs[:-1] or highs), 2)
    donchian_low_20 = round(min(lows[-21:-1]), 2) if n >= 21 else round(min(lows[:-1] or lows), 2)
    donchian_high_10 = round(max(highs[-11:-1]), 2) if n >= 11 else round(max(highs[:-1] or highs), 2)
    donchian_low_10 = round(min(lows[-11:-1]), 2) if n >= 11 else round(min(lows[:-1] or lows), 2)
    if n >= 21 and ref_price > donchian_high_20:
        donchian_signal = "breakout_20_high"
    elif n >= 21 and ref_price < donchian_low_20:
        donchian_signal = "breakdown_20_low"
    elif n >= 11 and ref_price > donchian_high_10:
        donchian_signal = "breakout_10_high"
    else:
        donchian_signal = "inside"

    # 4. ATR(14) & Risk Brackets
    trs: list[float] = []
    for idx in range(1, n):
        tr = max(
            highs[idx] - lows[idx],
            abs(highs[idx] - closes[idx - 1]),
            abs(lows[idx] - closes[idx - 1]),
        )
        trs.append(tr)
    atr_14 = round(sum(trs[-14:]) / len(trs[-14:]), 3) if trs else round(max(0.01, highs[-1] - lows[-1]), 3)
    atr_pct = round((atr_14 / ref_price) * 100.0, 2) if ref_price > 0 else 0.0
    atr_stop_loss_long = round(max(0.01, ref_price - 1.5 * atr_14), 2)
    recent_high_14 = max(highs[-14:]) if highs else ref_price
    atr_trailing_stop_long = round(max(0.01, recent_high_14 - 2.0 * atr_14), 2)
    atr_take_profit_2r = round(ref_price + 3.0 * atr_14, 2)

    # VCP volatility contraction ratio (prior 10 bars range vs preceding 20 bars range)
    vcp_contraction_ratio: Optional[float] = None
    if n >= 31:
        seg_recent = ordered[-11:-1]
        seg_prior = ordered[-31:-11]
        amp_recent = [(float(b["high"]) - float(b["low"])) / max(0.01, float(b["close"])) for b in seg_recent]
        amp_prior = [(float(b["high"]) - float(b["low"])) / max(0.01, float(b["close"])) for b in seg_prior]
        avg_recent = sum(amp_recent) / len(amp_recent)
        avg_prior = sum(amp_prior) / len(amp_prior)
        if avg_prior > 1e-6:
            vcp_contraction_ratio = round(avg_recent / avg_prior, 2)

    # 5. KDJ (9, 3, 3)
    k_val, d_val, j_val = 50.0, 50.0, 50.0
    prev_k, prev_d = 50.0, 50.0
    for idx in range(n):
        start = max(0, idx - 8)
        hh = max(highs[start : idx + 1])
        ll = min(lows[start : idx + 1])
        rsv = ((closes[idx] - ll) / (hh - ll)) * 100.0 if (hh - ll) > 1e-6 else 50.0
        prev_k, prev_d = k_val, d_val
        k_val = (2.0 / 3.0) * k_val + (1.0 / 3.0) * rsv
        d_val = (2.0 / 3.0) * d_val + (1.0 / 3.0) * k_val
        j_val = 3.0 * k_val - 2.0 * d_val
    kdj_k = round(k_val, 1)
    kdj_d = round(d_val, 1)
    kdj_j = round(j_val, 1)
    if k_val > d_val and prev_k <= prev_d:
        kdj_status = "金叉"
    elif k_val < d_val and prev_k >= prev_d:
        kdj_status = "死叉"
    elif j_val >= 90.0:
        kdj_status = "超买"
    elif j_val <= 15.0:
        kdj_status = "超卖"
    elif k_val > d_val:
        kdj_status = "多头"
    else:
        kdj_status = "偏弱"

    # 6. Wilder ADX(14) & +DI/-DI
    adx_14: Optional[float] = None
    plus_di_14: Optional[float] = None
    minus_di_14: Optional[float] = None
    adx_regime = "数据不足"
    adx_direction = "neutral"
    if n >= 29:
        dm_plus_list: list[float] = []
        dm_minus_list: list[float] = []
        tr_list: list[float] = []
        for idx in range(1, n):
            up_move = highs[idx] - highs[idx - 1]
            down_move = lows[idx - 1] - lows[idx]
            dm_plus_list.append(up_move if (up_move > down_move and up_move > 0) else 0.0)
            dm_minus_list.append(down_move if (down_move > up_move and down_move > 0) else 0.0)
            tr_list.append(
                max(
                    highs[idx] - lows[idx],
                    abs(highs[idx] - closes[idx - 1]),
                    abs(lows[idx] - closes[idx - 1]),
                )
            )
        p = 14
        atr_w = sum(tr_list[:p])
        dmp_w = sum(dm_plus_list[:p])
        dmm_w = sum(dm_minus_list[:p])
        dx_series: list[float] = []
        pdi = mdi = 0.0
        for idx in range(p, len(tr_list)):
            atr_w = atr_w - (atr_w / p) + tr_list[idx]
            dmp_w = dmp_w - (dmp_w / p) + dm_plus_list[idx]
            dmm_w = dmm_w - (dmm_w / p) + dm_minus_list[idx]
            pdi = (100.0 * dmp_w / atr_w) if atr_w > 1e-9 else 0.0
            mdi = (100.0 * dmm_w / atr_w) if atr_w > 1e-9 else 0.0
            dx = (100.0 * abs(pdi - mdi) / (pdi + mdi)) if (pdi + mdi) > 1e-9 else 0.0
            dx_series.append(dx)
        if dx_series:
            adx_val = sum(dx_series[: min(p, len(dx_series))]) / min(p, len(dx_series))
            for dx in dx_series[min(p, len(dx_series)) :]:
                adx_val = ((adx_val * (p - 1)) + dx) / p
            adx_14 = round(adx_val, 1)
            plus_di_14 = round(pdi, 1)
            minus_di_14 = round(mdi, 1)
            adx_direction = "bullish" if pdi > mdi else ("bearish" if mdi > pdi else "neutral")
            if adx_val >= 25.0:
                adx_regime = "强趋势(>=25)"
            elif adx_val >= 18.0:
                adx_regime = "温和趋势"
            else:
                adx_regime = "震荡整理(<18)"

    # 7. Volume Ratio (5d), OBV Trend, 20d VWAP & MFI(14)
    volume_ratio_5d: Optional[float] = None
    if n >= 6:
        prev5_avg = sum(vols[-6:-1]) / 5.0
        if prev5_avg > 0:
            volume_ratio_5d = round(vols[-1] / prev5_avg, 2)

    obv_series: list[float] = [0.0]
    for idx in range(1, n):
        if closes[idx] > closes[idx - 1]:
            obv_series.append(obv_series[-1] + vols[idx])
        elif closes[idx] < closes[idx - 1]:
            obv_series.append(obv_series[-1] - vols[idx])
        else:
            obv_series.append(obv_series[-1])
    obv_ma20 = sum(obv_series[-20:]) / min(20, len(obv_series))
    if obv_series[-1] > obv_ma20 * 1.02:
        obv_trend = "rising"
    elif obv_series[-1] < obv_ma20 * 0.98:
        obv_trend = "falling"
    else:
        obv_trend = "flat"

    vwap_20: Optional[float] = None
    vwap_bias_pct: Optional[float] = None
    vwap_slice = ordered[-min(20, n) :]
    tot_vol_20 = sum(max(0.0, float(b.get("volume") or 0.0)) for b in vwap_slice)
    if tot_vol_20 > 0:
        tp_vol = sum(
            ((float(b["high"]) + float(b["low"]) + float(b["close"])) / 3.0) * max(0.0, float(b.get("volume") or 0.0))
            for b in vwap_slice
        )
        vwap_20 = round(tp_vol / tot_vol_20, 2)
        if vwap_20 > 0:
            vwap_bias_pct = round(((ref_price - vwap_20) / vwap_20) * 100.0, 2)

    mfi_14: Optional[float] = None
    if n >= 15:
        pos_mf = neg_mf = 0.0
        for idx in range(n - 14, n):
            tp_cur = (highs[idx] + lows[idx] + closes[idx]) / 3.0
            tp_prev = (highs[idx - 1] + lows[idx - 1] + closes[idx - 1]) / 3.0
            mf = tp_cur * vols[idx]
            if tp_cur > tp_prev:
                pos_mf += mf
            elif tp_cur < tp_prev:
                neg_mf += mf
        if neg_mf <= 1e-9:
            mfi_14 = 100.0 if pos_mf > 0 else 50.0
        else:
            mfi_14 = round(100.0 - (100.0 / (1.0 + (pos_mf / neg_mf))), 1)

    # 8. Cross-Horizon ROC & Drawdown
    roc_5_pct = round(((ref_price - closes[-6]) / closes[-6]) * 100.0, 2) if n >= 6 and closes[-6] > 0 else None
    roc_20_pct = round(((ref_price - closes[-21]) / closes[-21]) * 100.0, 2) if n >= 21 and closes[-21] > 0 else None
    roc_60_pct = round(((ref_price - closes[-61]) / closes[-61]) * 100.0, 2) if n >= 61 and closes[-61] > 0 else None

    tail60_high = max(highs[-min(60, n) :])
    dist_from_high_60_pct = (
        round(((ref_price - tail60_high) / tail60_high) * 100.0, 2) if tail60_high > 0 else None
    )
    peak = 0.0
    max_dd = 0.0
    for c in closes[-min(60, n) :]:
        if c > peak:
            peak = c
        if peak > 0:
            dd = (peak - c) / peak
            if dd > max_dd:
                max_dd = dd
    max_drawdown_60_pct = round(max_dd * 100.0, 2)

    macd_dif, macd_dea, macd_hist = compute_macd_series(closes, 12, 26, 9)[-1]
    rsi_14 = _compute_rsi_series(closes, 14)
    w2s = evaluate_weak_to_strong(code, ordered)

    # Composite trend score (0-100)
    score = 50
    if is_bullish:
        score += 16
    elif is_bearish:
        score -= 15
    elif ma5 and ma20 and ma5 > ma20:
        score += 7
    if ma20 and ref_price > ma20:
        score += 6
    elif ma20 and ref_price < ma20:
        score -= 6
    if macd_dif > macd_dea and macd_hist > 0:
        score += 8
    elif macd_dif < macd_dea and macd_hist < 0:
        score -= 8
    if bias_ma5_pct is not None:
        if 0.0 <= bias_ma5_pct <= 4.5:
            score += 5
        elif bias_ma5_pct > 8.5:
            score -= 8
    if donchian_signal == "breakout_20_high":
        score += 7
    elif donchian_signal == "breakdown_20_low":
        score -= 9
    if obv_trend == "rising":
        score += 5
    elif obv_trend == "falling":
        score -= 5
    if kdj_status == "金叉":
        score += 4
    elif kdj_status == "死叉":
        score -= 4
    if adx_14 is not None and adx_14 >= 25.0:
        score += 5 if adx_direction == "bullish" else -5
    if vcp_contraction_ratio is not None and vcp_contraction_ratio < 0.70 and ma20 and ref_price >= ma20:
        score += 5
    trend_score = max(5, min(98, int(round(score))))

    return {
        "code": code,
        "bars_analyzed": n,
        "current_price": round(ref_price, 2),
        "sufficient_data": n >= 20,
        "ma5": _round_opt(ma5, 2),
        "ma10": _round_opt(ma10, 2),
        "ma20": _round_opt(ma20, 2),
        "ma60": _round_opt(ma60, 2),
        "ma_alignment": ma_alignment,
        "is_bullish_alignment": is_bullish,
        "bias_ma5_pct": bias_ma5_pct,
        "bias_ma20_pct": bias_ma20_pct,
        "bias_status": bias_status,
        "trend_score": trend_score,
        "boll_upper": boll_upper,
        "boll_mid": boll_mid,
        "boll_lower": boll_lower,
        "boll_pct_b": boll_pct_b,
        "boll_bandwidth_pct": boll_bandwidth_pct,
        "boll_squeeze": boll_squeeze,
        "boll_squeeze_breakout": boll_squeeze_breakout,
        "donchian_high_20": donchian_high_20,
        "donchian_low_20": donchian_low_20,
        "donchian_high_10": donchian_high_10,
        "donchian_low_10": donchian_low_10,
        "donchian_signal": donchian_signal,
        "atr_14": round(atr_14, 2),
        "atr_pct": atr_pct,
        "atr_stop_loss_long": atr_stop_loss_long,
        "atr_trailing_stop_long": atr_trailing_stop_long,
        "atr_take_profit_2r": atr_take_profit_2r,
        "vcp_contraction_ratio": vcp_contraction_ratio,
        "kdj_k": kdj_k,
        "kdj_d": kdj_d,
        "kdj_j": kdj_j,
        "kdj_status": kdj_status,
        "rsi_14": rsi_14,
        "adx_14": adx_14,
        "plus_di_14": plus_di_14,
        "minus_di_14": minus_di_14,
        "adx_regime": adx_regime,
        "adx_direction": adx_direction,
        "volume_ratio_5d": volume_ratio_5d,
        "obv_trend": obv_trend,
        "vwap_20": vwap_20,
        "vwap_bias_pct": vwap_bias_pct,
        "mfi_14": mfi_14,
        "roc_5_pct": roc_5_pct,
        "roc_20_pct": roc_20_pct,
        "roc_60_pct": roc_60_pct,
        "dist_from_high_60_pct": dist_from_high_60_pct,
        "max_drawdown_60_pct": max_drawdown_60_pct,
        "macd_dif": round(macd_dif, 3),
        "macd_dea": round(macd_dea, 3),
        "macd_hist": round(macd_hist, 3),
        "weak_to_strong": w2s,
    }


def compute_default_sniper_points(
    factors: dict[str, Any],
    ref_price: float,
) -> dict[str, Optional[float]]:
    """Derive deterministic sniper buy/stop/take-profit anchor prices from technical factors."""
    p = ref_price if ref_price > 0 else float(factors.get("current_price") or 0.0)
    if p <= 0:
        return {
            "ideal_buy": None,
            "secondary_buy": None,
            "stop_loss": None,
            "take_profit": None,
        }

    ma5 = factors.get("ma5")
    ma10 = factors.get("ma10")
    ma20 = factors.get("ma20")
    boll_lower = factors.get("boll_lower")
    donchian_low_10 = factors.get("donchian_low_10")
    donchian_high_20 = factors.get("donchian_high_20")
    atr_stop = factors.get("atr_stop_loss_long")
    atr_tp = factors.get("atr_take_profit_2r")

    candidates_buy1 = [v for v in (ma5, ma10, round(p * 0.985, 2)) if v and 0.85 * p <= float(v) <= p * 1.005]
    ideal_buy = round(max(candidates_buy1), 2) if candidates_buy1 else round(p * 0.98, 2)

    candidates_buy2 = [
        v
        for v in (ma20, donchian_low_10, boll_lower, round(ideal_buy * 0.965, 2))
        if v and 0.78 * p <= float(v) < ideal_buy
    ]
    secondary_buy = round(max(candidates_buy2), 2) if candidates_buy2 else round(ideal_buy * 0.96, 2)

    stop_candidates = [v for v in (atr_stop, round(secondary_buy * 0.96, 2)) if v and float(v) < ideal_buy]
    stop_loss = round(max(stop_candidates), 2) if stop_candidates else round(p * 0.93, 2)
    if stop_loss >= ideal_buy:
        stop_loss = round(ideal_buy * 0.95, 2)

    tp_candidates = [v for v in (atr_tp, donchian_high_20, round(p * 1.08, 2)) if v and float(v) > p * 1.02]
    take_profit = round(max(tp_candidates), 2) if tp_candidates else round(p * 1.08, 2)

    return {
        "ideal_buy": ideal_buy,
        "secondary_buy": secondary_buy,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
    }
