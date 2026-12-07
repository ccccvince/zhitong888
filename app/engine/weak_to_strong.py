from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

from app.engine.market_feed import MarketDataManager, POPULAR_STOCKS, compute_sma_series
from app.models import MarketMode, QuoteSnapshot
from app.storage import now_str


PATTERN_META: dict[str, dict[str, str]] = {
    "DIVERGENCE_REPAIR": {
        "label": "分歧转强",
        "short_desc": "连板/涨停晋级失败或炸板回落后，次日快速修复反包或走强",
    },
    "TREND_PULLBACK": {
        "label": "趋势止跌转强",
        "short_desc": "上升趋势中缩量回调或跌破短均线诱空后，放量中大阳线收复失地",
    },
    "SECTOR_CATCHUP": {
        "label": "板块补涨转强",
        "short_desc": "板块核心股走高后，原本掉队/折价的同题材标的放量拉升、高低切换",
    },
    "NONE": {
        "label": "未触发",
        "short_desc": "暂未形成明确弱转强形态",
    },
}


def _limit_ratio_for_code(code: str) -> float:
    c = (code or "").strip()
    if c.startswith(("300", "301", "688", "689")):
        return 0.20
    if c.startswith(("8", "4", "920")):
        return 0.30
    return 0.10


def _board_name_for_code(code: str) -> str:
    c = (code or "").strip()
    if c.startswith(("300", "301")):
        return "创业板"
    if c.startswith(("688", "689")):
        return "科创板"
    if c.startswith(("8", "4", "920")):
        return "北交所"
    return "主板"


def _merge_quote_into_bars(
    bars: list[dict[str, Any]],
    quote: Optional[QuoteSnapshot],
    ref_trade_date: str = "",
) -> list[dict[str, Any]]:
    ordered = [dict(b) for b in sorted(bars or [], key=lambda x: str(x.get("trade_date") or ""))]
    if quote is None or quote.price <= 0:
        return ordered

    q_date = ref_trade_date or (quote.updated_at[:10] if quote.updated_at else "")
    q_open = quote.open if quote.open > 0 else (quote.pre_close if quote.pre_close > 0 else quote.price)
    q_high = max(quote.high if quote.high > 0 else quote.price, quote.price, q_open)
    q_low = min(quote.low if quote.low > 0 else quote.price, quote.price, q_open)
    live_bar = {
        "trade_date": q_date or (str(ordered[-1]["trade_date"]) if ordered else "LIVE"),
        "open": round(float(q_open), 3),
        "high": round(float(q_high), 3),
        "low": round(float(q_low), 3),
        "close": round(float(quote.price), 3),
        "volume": max(0.0, float(quote.volume or 0.0)),
    }
    if not ordered:
        return [live_bar]

    last_date = str(ordered[-1].get("trade_date") or "")
    if q_date and q_date == last_date:
        # Merge live intraday snapshot into the latest bar without losing existing volume if quote vol is 0
        merged = dict(ordered[-1])
        merged["open"] = live_bar["open"] if quote.open > 0 else float(merged.get("open") or live_bar["open"])
        merged["high"] = max(float(merged.get("high") or live_bar["high"]), live_bar["high"])
        merged["low"] = (
            min(float(merged.get("low") or live_bar["low"]), live_bar["low"])
            if float(merged.get("low") or 0.0) > 0
            else live_bar["low"]
        )
        merged["close"] = live_bar["close"]
        if live_bar["volume"] > 0:
            merged["volume"] = live_bar["volume"]
        ordered[-1] = merged
    elif q_date and q_date > last_date:
        ordered.append(live_bar)
    else:
        # Update close of latest bar if quote is newer/intraday without date advance
        merged = dict(ordered[-1])
        merged["close"] = live_bar["close"]
        merged["high"] = max(float(merged.get("high") or live_bar["high"]), live_bar["close"])
        if float(merged.get("low") or 0.0) > 0:
            merged["low"] = min(float(merged["low"]), live_bar["close"])
        if live_bar["volume"] > 0:
            merged["volume"] = live_bar["volume"]
        ordered[-1] = merged
    return ordered


def evaluate_weak_to_strong(
    code: str,
    bars: list[dict[str, Any]],
    *,
    quote: Optional[QuoteSnapshot] = None,
    sector_context: Optional[dict[str, Any]] = None,
    ref_trade_date: str = "",
) -> dict[str, Any]:
    """Evaluate all three A-share weak-to-strong patterns deterministically (no lookahead)."""
    ordered = _merge_quote_into_bars(bars, quote, ref_trade_date=ref_trade_date)
    if len(ordered) < 6:
        return {
            "code": code,
            "matched": False,
            "pattern_type": "NONE",
            "pattern_label": PATTERN_META["NONE"]["label"],
            "score": 0,
            "strength_grade": "WATCH",
            "sub_scores": {
                "DIVERGENCE_REPAIR": 0,
                "TREND_PULLBACK": 0,
                "SECTOR_CATCHUP": 0,
            },
            "reasons": ["历史K线不足6日，暂无法判定弱转强形态"],
            "risk_notes": [],
            "trigger_price": None,
            "stop_loss": None,
            "take_profit": None,
            "change_pct": 0.0,
            "volume_ratio_5d": None,
        }

    opens = [float(b.get("open") or b.get("close") or 0.0) for b in ordered]
    highs = [max(float(b.get("high") or 0.0), float(b.get("close") or 0.0)) for b in ordered]
    lows = [
        min(float(b.get("low") or 0.0), float(b.get("close") or 0.0))
        if float(b.get("low") or 0.0) > 0
        else float(b.get("close") or 0.0)
        for b in ordered
    ]
    closes = [float(b.get("close") or 0.0) for b in ordered]
    vols = [max(0.0, float(b.get("volume") or 0.0)) for b in ordered]
    n = len(ordered)
    lim_ratio = _limit_ratio_for_code(code)

    cur_open, cur_high, cur_low, cur_close, cur_vol = opens[-1], highs[-1], lows[-1], closes[-1], vols[-1]
    prev_open, prev_high, prev_low, prev_close, prev_vol = opens[-2], highs[-2], lows[-2], closes[-2], vols[-2]
    prev2_close = closes[-3] if n >= 3 else prev_open

    cur_chg_pct = ((cur_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
    cur_open_pct = ((cur_open - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
    cur_body_pct = ((cur_close - cur_open) / cur_open * 100.0) if cur_open > 0 else 0.0
    cur_range = max(1e-6, cur_high - cur_low)
    close_pos_in_range = (cur_close - cur_low) / cur_range  # 1.0 = closed at high
    upper_shadow_pct = ((cur_high - max(cur_open, cur_close)) / cur_close * 100.0) if cur_close > 0 else 0.0

    prev_chg_pct = ((prev_close - prev2_close) / prev2_close * 100.0) if prev2_close > 0 else 0.0
    prev_high_pct = ((prev_high - prev2_close) / prev2_close * 100.0) if prev2_close > 0 else 0.0
    prev_fade_pct = ((prev_high - prev_close) / prev_high * 100.0) if prev_high > 0 else 0.0

    prev5_vols = vols[max(0, n - 6) : n - 1]
    avg_vol_5 = sum(prev5_vols) / len(prev5_vols) if prev5_vols else 0.0
    vol_ratio_5d = round(cur_vol / avg_vol_5, 2) if avg_vol_5 > 0 else None

    ma5_s = compute_sma_series(closes, 5, decimals=3)
    ma10_s = compute_sma_series(closes, 10, decimals=3)
    ma20_s = compute_sma_series(closes, 20, decimals=3)
    ma5 = ma5_s[-1]
    ma10 = ma10_s[-1]
    ma20 = ma20_s[-1]
    prev_ma5 = ma5_s[-2] if n >= 2 else None
    prev_ma10 = ma10_s[-2] if n >= 2 else None

    # ------------------------------------------------------------------
    # Pattern 1: DIVERGENCE_REPAIR (连板/涨停后的分歧转强)
    # ------------------------------------------------------------------
    div_score = 0
    div_reasons: list[str] = []

    # Check limit-up gene in recent 3 prior bars (excluding today)
    recent_limit_up_idx: Optional[int] = None
    for offset in (2, 3, 4):
        idx = n - offset
        if idx >= 1 and closes[idx - 1] > 0:
            chg = (closes[idx] - closes[idx - 1]) / closes[idx - 1]
            if chg >= lim_ratio * 0.90:
                recent_limit_up_idx = idx
                break

    # Yesterday blown limit-up / failed promotion (炸板回落 / 冲高分歧)
    blown_limit_up = (
        prev_high_pct >= lim_ratio * 78.0
        and prev_fade_pct >= 2.8
    )
    # Yesterday divergence after prior limit-up (前日涨停 + 昨日分歧回落/收阴)
    post_zt_divergence = (
        recent_limit_up_idx is not None
        and recent_limit_up_idx < n - 2
        and (prev_chg_pct <= 2.2 or prev_close < prev_open or prev_fade_pct >= 2.5)
    )

    if blown_limit_up or post_zt_divergence:
        if blown_limit_up:
            div_score += 34
            div_reasons.append(f"前日冲高 +{prev_high_pct:.1f}% 后炸板/分歧回落 {prev_fade_pct:.1f}%")
        if post_zt_divergence:
            div_score += 28 if not blown_limit_up else 10
            div_reasons.append("近3日具备涨停基因且前日完成情绪分歧换手")

        # Today's repair strength
        if cur_chg_pct >= lim_ratio * 90.0:
            div_score += 30
            div_reasons.append(f"今日强势反包封板 (+{cur_chg_pct:.2f}%)，情绪彻底转强")
        elif cur_chg_pct >= 3.0 and close_pos_in_range >= 0.65:
            div_score += 24
            div_reasons.append(f"今日快速修复走强 (+{cur_chg_pct:.2f}%)，收盘靠近全天高位")
        elif cur_chg_pct >= 1.8 and cur_close > max(prev_open, prev_close):
            div_score += 18
            div_reasons.append(f"今日阳线反包前日实体 (+{cur_chg_pct:.2f}%)")
        else:
            div_score -= 18

        if cur_open_pct >= -0.5 and cur_close > prev_high * 0.985:
            div_score += 16
            div_reasons.append("开盘承接强且收复前日分歧高点，走出趋势新高")
        elif cur_open_pct >= 0.5:
            div_score += 8
            div_reasons.append(f"次日平/高开 (+{cur_open_pct:.2f}%) 体现超预期承接")

        if vol_ratio_5d is not None and vol_ratio_5d >= 1.1:
            div_score += 8
            div_reasons.append(f"量能承接活跃 (5日量比 {vol_ratio_5d:.2f}x)")
        elif cur_vol > 0 and prev_vol > 0 and cur_vol >= prev_vol * 0.85:
            div_score += 5

        if upper_shadow_pct > 3.5:
            div_score -= 12

    div_score = max(0, min(100, div_score))

    # ------------------------------------------------------------------
    # Pattern 2: TREND_PULLBACK (趋势回调中的止跌转强)
    # ------------------------------------------------------------------
    trend_score = 0
    trend_reasons: list[str] = []

    ma20_rising = False
    if n >= 25 and ma20 is not None and ma20_s[-6] is not None:
        ma20_rising = ma20 >= ma20_s[-6] * 0.995
    in_uptrend = bool(
        (ma10 is not None and ma20 is not None and ma10 >= ma20 * 0.985 and cur_close >= ma20 * 0.985)
        or (ma20_rising and ma20 is not None and cur_close >= ma20 * 0.99)
        or (n < 20 and ma5 is not None and cur_close >= ma5)
    )

    if in_uptrend and n >= 8:
        # Inspect prior 2..5 days pullback window
        pb_start = max(0, n - 5)
        pb_end = n - 1
        pb_closes = closes[pb_start:pb_end]
        pb_opens = opens[pb_start:pb_end]
        pb_vols = vols[pb_start:pb_end]
        recent_10_high = max(highs[max(0, n - 11) : n - 1])
        pb_min_close = min(pb_closes)
        retrace_pct = ((recent_10_high - pb_min_close) / recent_10_high * 100.0) if recent_10_high > 0 else 0.0
        down_days = sum(
            1 for i in range(pb_start, pb_end)
            if closes[i] < opens[i] or (i > 0 and closes[i] < closes[i - 1])
        )
        broke_short_ma = bool(
            (prev_ma5 is not None and prev_close < prev_ma5)
            or (prev_ma10 is not None and prev_low < prev_ma10)
        )

        # Volume contraction during pullback
        prior_base_vols = vols[max(0, n - 11) : max(1, n - 4)]
        avg_base_vol = sum(prior_base_vols) / len(prior_base_vols) if prior_base_vols else avg_vol_5
        avg_pb_vol = sum(pb_vols[-3:]) / len(pb_vols[-3:]) if pb_vols else 0.0
        vol_shrunk = avg_base_vol > 0 and avg_pb_vol < avg_base_vol * 0.92
        vol_expand_vs_pb = (cur_vol / avg_pb_vol) if avg_pb_vol > 0 else 0.0

        # Today strong bullish reversal candle
        strong_yang = cur_close > cur_open and cur_chg_pct >= 2.8 and cur_body_pct >= 2.0 and close_pos_in_range >= 0.62
        reclaimed_ma = bool(ma5 is not None and cur_close > ma5 and (ma10 is None or cur_close >= ma10 * 0.995))
        reclaimed_prev = cur_close > max(prev_open, prev_close)

        if (retrace_pct >= 2.5 or down_days >= 2 or broke_short_ma) and strong_yang and reclaimed_ma:
            trend_score += 28
            trend_reasons.append("中期维持上升趋势结构，MA20 支撑有效")
            if broke_short_ma:
                trend_score += 18
                trend_reasons.append("前日跌破短均线诱空洗盘，今日一举收复 MA5/MA10")
            elif retrace_pct >= 2.5:
                trend_score += 14
                trend_reasons.append(f"前期自高点健康回撤 {retrace_pct:.1f}% ({down_days}日整理)")

            if vol_shrunk:
                trend_score += 14
                trend_reasons.append("回调阶段呈明显缩量抛压衰竭")

            if cur_chg_pct >= 4.5:
                trend_score += 20
                trend_reasons.append(f"今日放量中大阳线 (+{cur_chg_pct:.2f}%) 强势收复失地")
            else:
                trend_score += 14
                trend_reasons.append(f"今日实体中阳线 (+{cur_chg_pct:.2f}%) 止跌转强")

            if vol_expand_vs_pb >= 1.35 or (vol_ratio_5d is not None and vol_ratio_5d >= 1.35):
                ratio_disp = max(vol_expand_vs_pb, vol_ratio_5d or 0.0)
                trend_score += 18
                trend_reasons.append(f"转强当日明显放量 ({ratio_disp:.2f}x 均量)，资金回流确认")
            elif vol_expand_vs_pb >= 1.10:
                trend_score += 8
            else:
                trend_score -= 10

            if reclaimed_prev and cur_close > prev_high:
                trend_score += 6
            if upper_shadow_pct > 3.5:
                trend_score -= 10

    trend_score = max(0, min(100, trend_score))

    # ------------------------------------------------------------------
    # Pattern 3: SECTOR_CATCHUP (板块轮动中的补涨/掉队转强)
    # ------------------------------------------------------------------
    catchup_score = 0
    catchup_reasons: list[str] = []

    prior_5d_pct = (
        ((prev_close - closes[-6]) / closes[-6] * 100.0)
        if n >= 6 and closes[-6] > 0
        else 0.0
    )
    prior_5_high = max(highs[max(0, n - 6) : n - 1])
    broke_5d_high = cur_close > prior_5_high * 0.995
    vol_surge = vol_ratio_5d is not None and vol_ratio_5d >= 1.30

    if sector_context:
        sec_name = str(sector_context.get("sector_name") or "所属板块")
        leader_name = str(sector_context.get("leader_name") or "")
        leader_5d = float(sector_context.get("leader_5d_pct") or 0.0)
        sec_avg_5d = float(sector_context.get("sector_avg_5d_pct") or 0.0)
        sec_net = float(sector_context.get("sector_net_inflow") or 0.0)
        discount_vs_leader = leader_5d - prior_5d_pct

        if (leader_5d >= 5.0 or sec_avg_5d >= 2.5 or sec_net > 0) and discount_vs_leader >= 3.5:
            if cur_chg_pct >= 2.5 and cur_close > cur_open:
                catchup_score += 32
                if leader_name:
                    catchup_reasons.append(
                        f"{sec_name}核心股 {leader_name} 近5日涨 +{leader_5d:.1f}%，该股前期滞涨折价 {discount_vs_leader:.1f}%"
                    )
                else:
                    catchup_reasons.append(f"{sec_name}走强，该股前期滞涨折价 {discount_vs_leader:.1f}%")

                if cur_chg_pct >= 4.5:
                    catchup_score += 26
                    catchup_reasons.append(f"今日放量拉升 +{cur_chg_pct:.2f}%，快速缩小板块折价")
                else:
                    catchup_score += 18
                    catchup_reasons.append(f"今日走强 +{cur_chg_pct:.2f}%，呈现高低切换补涨")

                if vol_surge:
                    catchup_score += 22
                    catchup_reasons.append(f"成交显著放量 (5日量比 {vol_ratio_5d:.2f}x)，资金外溢切入")
                elif vol_ratio_5d is not None and vol_ratio_5d >= 1.1:
                    catchup_score += 10

                if broke_5d_high:
                    catchup_score += 10
                    catchup_reasons.append("放量突破近5日平台高点")
                if sec_net > 0:
                    catchup_score += 8
    else:
        # Standalone laggard-to-leader catchup heuristic when no explicit peer context is provided
        if -8.0 <= prior_5d_pct <= 2.5 and cur_chg_pct >= 3.2 and cur_close > cur_open and vol_surge:
            catchup_score += 30
            catchup_reasons.append(f"前5日滞涨横盘 ({prior_5d_pct:+.1f}%)，相对位置偏低")
            catchup_score += 24 if cur_chg_pct >= 5.0 else 18
            catchup_reasons.append(f"今日突然放量拉升 (+{cur_chg_pct:.2f}%)，出现高低切换补涨特征")
            if vol_ratio_5d is not None and vol_ratio_5d >= 1.50:
                catchup_score += 22
                catchup_reasons.append(f"量能骤增 (5日量比 {vol_ratio_5d:.2f}x)，资金明显切入")
            else:
                catchup_score += 12
            if broke_5d_high:
                catchup_score += 10
                catchup_reasons.append("突破近5日震荡高点，缩小前期折价")

    if upper_shadow_pct > 3.5:
        catchup_score -= 10
    catchup_score = max(0, min(100, catchup_score))

    # ------------------------------------------------------------------
    # Select best pattern & compute risk brackets
    # ------------------------------------------------------------------
    sub_scores = {
        "DIVERGENCE_REPAIR": div_score,
        "TREND_PULLBACK": trend_score,
        "SECTOR_CATCHUP": catchup_score,
    }
    reasons_map = {
        "DIVERGENCE_REPAIR": div_reasons,
        "TREND_PULLBACK": trend_reasons,
        "SECTOR_CATCHUP": catchup_reasons,
    }

    best_type = max(sub_scores, key=lambda k: sub_scores[k])
    best_score = sub_scores[best_type]
    matched = best_score >= 58
    if not matched:
        pattern_type = "NONE"
        reasons = reasons_map[best_type] if best_score >= 30 else ["暂未满足分歧修复、趋势止跌或板块补涨转强条件"]
    else:
        pattern_type = best_type
        reasons = reasons_map[best_type]

    if best_score >= 82:
        grade = "S"
    elif best_score >= 70:
        grade = "A"
    elif best_score >= 58:
        grade = "B"
    else:
        grade = "WATCH"

    # Risk notes
    risk_notes: list[str] = []
    bias_ma5_pct = ((cur_close - ma5) / ma5 * 100.0) if ma5 and ma5 > 0 else 0.0
    if bias_ma5_pct > 7.5:
        risk_notes.append(f"MA5 乖离率偏高 (+{bias_ma5_pct:.1f}%)，防次日高开低走分化")
    if upper_shadow_pct > 3.0:
        risk_notes.append(f"上影线较长 ({upper_shadow_pct:.1f}%)，上方存在抛压")
    if ma20 is not None and cur_close < ma20:
        risk_notes.append("股价仍位于 MA20 下方，注意均线压制与仓位控制")

    # Actionable sniper levels
    trs = [
        max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        for i in range(1, n)
    ]
    atr_14 = (sum(trs[-14:]) / len(trs[-14:])) if trs else max(0.01, cur_high - cur_low)
    trigger_price = round(
        max(prev_high * 0.995, ma5 or cur_close) if pattern_type == "DIVERGENCE_REPAIR" else cur_close,
        2,
    )
    stop_candidates = [cur_low * 0.985, cur_close - 1.5 * atr_14, cur_close * 0.94]
    if ma10 is not None and ma10 < cur_close:
        stop_candidates.append(ma10 * 0.98)
    stop_loss = round(max(0.01, min(cur_close * 0.97, max(stop_candidates))), 2)
    take_profit = round(max(cur_close * 1.09, cur_close + 2.5 * atr_14), 2)

    return {
        "code": code,
        "matched": matched,
        "pattern_type": pattern_type,
        "pattern_label": PATTERN_META[pattern_type]["label"],
        "score": best_score,
        "strength_grade": grade,
        "sub_scores": sub_scores,
        "reasons": reasons,
        "risk_notes": risk_notes,
        "trigger_price": trigger_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "change_pct": round(cur_chg_pct, 2),
        "volume_ratio_5d": vol_ratio_5d,
    }


def screen_weak_to_strong_stocks(
    feed: MarketDataManager,
    *,
    watch_items: Optional[list[tuple[str, str]]] = None,
    pattern: str = "ALL",
    min_score: int = 58,
    only_watchlist: bool = False,
    keyword: str = "",
    flow_service: Any = None,
) -> dict[str, Any]:
    """Scan watchlist, recent limit-up pool, and active A-share candidates for weak-to-strong signals."""
    pat_norm = (pattern or "ALL").strip().upper()
    if pat_norm not in ("ALL", "DIVERGENCE_REPAIR", "TREND_PULLBACK", "SECTOR_CATCHUP"):
        pat_norm = "ALL"
    kw = (keyword or "").strip().lower()
    watch_list = watch_items or []
    watch_set = {c for c, _ in watch_list}

    candidates: dict[str, dict[str, str]] = {}
    for c, name in watch_list:
        candidates[c] = {"short_name": name or c, "industry": "", "origin": "自选股"}

    if not only_watchlist:
        # 1. Include recent 5-day limit-up pool (ideal for 分歧转强 & 板块补涨)
        try:
            zt_res = feed.screen_limit_up_stocks(days=5, board="ALL", min_count=1, watch_items=watch_list)
            for it in zt_res.items[:30]:
                candidates.setdefault(
                    it.stock_code,
                    {
                        "short_name": it.short_name or it.stock_code,
                        "industry": it.industry or "",
                        "origin": "近5日涨停池",
                    },
                )
                if it.industry and not candidates[it.stock_code].get("industry"):
                    candidates[it.stock_code]["industry"] = it.industry
        except Exception:
            pass

        # 2. Include market money-flow active leaders/peers
        if flow_service is not None:
            try:
                mf = flow_service.fetch_market_money_flow(direction="in", limit=20, watch_codes=watch_set)
                for st in (mf.get("stocks") or [])[:15]:
                    sc = str(st.get("stock_code") or "")
                    if len(sc) == 6 and sc.isdigit():
                        candidates.setdefault(
                            sc,
                            {
                                "short_name": str(st.get("short_name") or sc),
                                "industry": str(st.get("sector") or ""),
                                "origin": "资金流入活跃",
                            },
                        )
            except Exception:
                pass

        # 3. Always include popular liquid A-shares for trend pullback & catchup coverage
        for sc, info in POPULAR_STOCKS.items():
            candidates.setdefault(
                sc,
                {
                    "short_name": str(info.get("name") or sc),
                    "industry": str(info.get("industry") or ""),
                    "origin": "活跃标的池",
                },
            )

    # Pre-filter by keyword if provided
    if kw:
        candidates = {
            c: meta
            for c, meta in candidates.items()
            if kw in c.lower()
            or kw in (meta.get("short_name") or "").lower()
            or kw in (meta.get("industry") or "").lower()
        }

    # Cap candidate pool to keep latency fast
    codes = list(candidates.keys())[:45]
    quotes: dict[str, QuoteSnapshot] = {}
    if codes:
        try:
            code_pairs = [(c, candidates[c].get("short_name") or c) for c in codes]
            quotes = feed.fetch_real_quotes(code_pairs)
        except Exception:
            quotes = {}

    bars_map: dict[str, list[dict[str, Any]]] = {}

    def _load_bars(c: str) -> tuple[str, list[dict[str, Any]]]:
        try:
            return c, feed.fetch_daily_kline(c, days=35)
        except Exception:
            return c, []

    if codes:
        with ThreadPoolExecutor(max_workers=min(8, len(codes))) as pool:
            futs = [pool.submit(_load_bars, c) for c in codes]
            for fut in as_completed(futs):
                c, b = fut.result()
                if b:
                    bars_map[c] = b

    # Build sector/industry 5d leader map for Pattern 3 (板块轮动补涨)
    sector_stats: dict[str, list[tuple[str, str, float]]] = {}
    for c in codes:
        bars = bars_map.get(c)
        if not bars or len(bars) < 6:
            continue
        ordered = sorted(bars, key=lambda x: str(x.get("trade_date") or ""))
        c_now = quotes[c].price if c in quotes and quotes[c].price > 0 else float(ordered[-1]["close"])
        c_5ago = float(ordered[-6]["close"])
        pct_5d = ((c_now - c_5ago) / c_5ago * 100.0) if c_5ago > 0 else 0.0
        ind = (candidates[c].get("industry") or "").strip() or "活跃主线"
        sname = (quotes[c].short_name if c in quotes and quotes[c].short_name else candidates[c]["short_name"])
        sector_stats.setdefault(ind, []).append((c, sname, pct_5d))

    sector_leader_map: dict[str, dict[str, Any]] = {}
    for ind, members in sector_stats.items():
        if len(members) < 2:
            continue
        members_sorted = sorted(members, key=lambda x: x[2], reverse=True)
        leader_c, leader_name, leader_pct = members_sorted[0]
        avg_pct = sum(m[2] for m in members) / len(members)
        sector_leader_map[ind] = {
            "sector_name": ind,
            "leader_code": leader_c,
            "leader_name": leader_name,
            "leader_5d_pct": round(leader_pct, 2),
            "sector_avg_5d_pct": round(avg_pct, 2),
        }

    items: list[dict[str, Any]] = []
    pattern_counts = {
        "DIVERGENCE_REPAIR": 0,
        "TREND_PULLBACK": 0,
        "SECTOR_CATCHUP": 0,
    }

    for c in codes:
        bars = bars_map.get(c)
        if not bars or len(bars) < 6:
            continue
        q = quotes.get(c)
        ind = (candidates[c].get("industry") or "").strip() or "活跃主线"
        sec_ctx = sector_leader_map.get(ind)
        if sec_ctx and sec_ctx.get("leader_code") == c:
            sec_ctx = None  # Leader itself is not a catchup laggard

        res = evaluate_weak_to_strong(c, bars, quote=q, sector_context=sec_ctx)
        score = int(res["score"])
        ptype = str(res["pattern_type"])

        # Allow filtering by specific sub-pattern even if another sub-pattern scored slightly higher
        if pat_norm != "ALL":
            sub_s = int(res["sub_scores"].get(pat_norm) or 0)
            if sub_s < min_score:
                continue
            ptype = pat_norm
            score = sub_s
        else:
            if score < min_score or ptype == "NONE":
                continue

        if ptype in pattern_counts:
            pattern_counts[ptype] += 1

        sname = (q.short_name if q and q.short_name else candidates[c]["short_name"]) or c
        last_px = round(q.price, 2) if q and q.price > 0 else round(float(bars[-1]["close"]), 2)
        items.append(
            {
                "stock_code": c,
                "short_name": sname,
                "board": _board_name_for_code(c),
                "industry": candidates[c].get("industry") or "",
                "origin": candidates[c].get("origin") or "",
                "last_price": last_px,
                "change_pct": res["change_pct"],
                "turnover_ratio": round(float(q.turnover_ratio), 2) if q else 0.0,
                "volume_ratio_5d": res["volume_ratio_5d"],
                "pattern_type": ptype,
                "pattern_label": PATTERN_META.get(ptype, PATTERN_META["NONE"])["label"],
                "score": score,
                "strength_grade": "S" if score >= 82 else ("A" if score >= 70 else "B"),
                "sub_scores": res["sub_scores"],
                "reasons": res["reasons"],
                "risk_notes": res["risk_notes"],
                "trigger_price": res["trigger_price"],
                "stop_loss": res["stop_loss"],
                "take_profit": res["take_profit"],
                "in_watchlist": c in watch_set,
            }
        )

    items.sort(key=lambda x: (x["score"], x["change_pct"]), reverse=True)
    return {
        "pattern": pat_norm,
        "min_score": min_score,
        "total_scanned": len(codes),
        "total_hits": len(items),
        "pattern_counts": pattern_counts,
        "scanned_at": now_str(),
        "items": items,
    }
