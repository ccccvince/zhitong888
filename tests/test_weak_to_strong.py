from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from app.config import Settings
from app.engine.backtester import run_backtest
from app.engine.paper_broker import PaperBroker
from app.engine.quant_factors import compute_quant_factors
from app.engine.strategy_playbooks import get_playbook, list_playbooks
from app.engine.strategy_runner import StrategyRunner
from app.engine.weak_to_strong import evaluate_weak_to_strong
from app.main import create_app
from app.models import (
    AutoStrategyRuleRequest,
    BacktestRequest,
    OrderBookLevel,
    OrderStatus,
    QuoteSnapshot,
)
from app.storage import Database


def _bar(date: str, o: float, h: float, l: float, c: float, v: float) -> dict:
    return {
        "trade_date": date,
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": v,
    }


def _make_divergence_repair_bars() -> list[dict]:
    # Steady base, limit-up on day 7, blown limit-up / divergence pullback on day 8, strong repair on day 9
    bars = [
        _bar("2026-11-20", 10.0, 10.2, 9.9, 10.0, 100000),
        _bar("2026-11-21", 10.0, 10.3, 9.9, 10.1, 105000),
        _bar("2026-11-24", 10.1, 10.4, 10.0, 10.2, 110000),
        _bar("2026-11-25", 10.2, 10.4, 10.1, 10.3, 108000),
        _bar("2026-11-26", 10.3, 10.6, 10.2, 10.5, 115000),
        _bar("2026-11-27", 10.5, 11.55, 10.45, 11.55, 220000),  # +10% limit up
        _bar("2026-11-28", 11.70, 12.68, 11.30, 11.45, 260000),  # touched +9.8%, faded >9% (炸板分歧)
        _bar("2026-12-01", 11.65, 12.60, 11.55, 12.60, 290000),  # +10% rapid repair & breakout
    ]
    return bars


def _make_trend_pullback_bars() -> list[dict]:
    # 22-day uptrend -> 3-day shrinking pullback below MA5 -> big high-volume bullish candle reclaiming MA5
    bars = []
    px = 10.0
    for i in range(1, 21):
        px = round(px + 0.15, 2)
        bars.append(_bar(f"2026-10-{i:02d}", px - 0.1, px + 0.15, px - 0.18, px, 150000))
    # 3-day shrinking volume pullback dipping below MA5
    bars.append(_bar("2026-11-01", 12.95, 13.00, 12.65, 12.70, 105000))
    bars.append(_bar("2026-11-02", 12.68, 12.75, 12.40, 12.48, 92000))
    bars.append(_bar("2026-11-03", 12.45, 12.55, 12.25, 12.35, 85000))
    # Big high-volume reversal yang candle reclaiming MA5 and prior highs
    bars.append(_bar("2026-11-04", 12.40, 13.28, 12.38, 13.22, 235000))
    return bars


def _make_sector_catchup_bars() -> list[dict]:
    # Prior 5 days flat/weak, then sudden high-volume surge
    bars = [
        _bar("2026-11-18", 20.0, 20.3, 19.8, 20.1, 100000),
        _bar("2026-11-19", 20.1, 20.2, 19.7, 19.9, 98000),
        _bar("2026-11-20", 19.9, 20.1, 19.6, 19.8, 95000),
        _bar("2026-11-21", 19.8, 20.0, 19.5, 19.7, 94000),
        _bar("2026-11-24", 19.7, 19.9, 19.4, 19.6, 92000),
        _bar("2026-11-25", 19.6, 19.85, 19.4, 19.65, 96000),
        _bar("2026-11-26", 19.75, 20.95, 19.70, 20.88, 210000),  # +6.26%, vol > 2.1x
    ]
    return bars


def test_weak_to_strong_three_patterns():
    # 1. Divergence repair (分歧转强)
    div_res = evaluate_weak_to_strong("000001", _make_divergence_repair_bars())
    assert div_res["matched"] is True
    assert div_res["pattern_type"] == "DIVERGENCE_REPAIR"
    assert div_res["score"] >= 70
    assert div_res["stop_loss"] < 12.60 < div_res["take_profit"]

    # 2. Trend pullback reversal (趋势回调止跌转强)
    tp_res = evaluate_weak_to_strong("600519", _make_trend_pullback_bars())
    assert tp_res["matched"] is True
    assert tp_res["pattern_type"] == "TREND_PULLBACK"
    assert tp_res["score"] >= 70
    assert any("放量" in r or "收复" in r for r in tp_res["reasons"])

    # 3. Sector rotation catchup (板块轮动补涨转强)
    sec_ctx = {
        "sector_name": "算力AI",
        "leader_code": "300308",
        "leader_name": "中际旭创",
        "leader_5d_pct": 16.5,
        "sector_avg_5d_pct": 6.2,
        "sector_net_inflow": 350000000.0,
    }
    cu_res = evaluate_weak_to_strong("002230", _make_sector_catchup_bars(), sector_context=sec_ctx)
    assert cu_res["matched"] is True
    assert cu_res["pattern_type"] == "SECTOR_CATCHUP"
    assert cu_res["score"] >= 70
    assert any("中际旭创" in r or "折价" in r for r in cu_res["reasons"])


def test_quant_factors_and_playbook_include_weak_to_strong():
    factors = compute_quant_factors("000001", _make_divergence_repair_bars())
    assert "weak_to_strong" in factors
    assert factors["weak_to_strong"]["matched"] is True
    assert factors["weak_to_strong"]["pattern_type"] == "DIVERGENCE_REPAIR"

    playbooks = list_playbooks()
    assert any(p["id"] == "weak_to_strong" for p in playbooks)
    pb = get_playbook("weak_to_strong")
    assert pb["id"] == "weak_to_strong"


def test_strategy_runner_and_backtester_weak_to_strong(tmp_path: Path):
    db = Database(tmp_path / "w2s.db")
    broker = PaperBroker(db)
    runner = StrategyRunner(db, broker)

    rule = runner.add_strategy(
        AutoStrategyRuleRequest(
            stock_code="000001",
            strategy_type="WEAK_TO_STRONG",
            lower_price=11.20,
            upper_price=14.00,
            order_qty=200,
        )
    )
    assert rule.strategy_type == "WEAK_TO_STRONG"

    # Historical bars up to yesterday (blown limit-up day); live quote `q` is today's rapid repair
    hist_bars = _make_divergence_repair_bars()[:-1]
    q = QuoteSnapshot(
        stock_code="000001",
        short_name="平安银行",
        price=12.60,
        pre_close=11.45,
        open=11.65,
        high=12.60,
        low=11.55,
        volume=290000,
        limit_up=12.60,
        limit_down=10.31,
        asks=[OrderBookLevel(price=12.60, volume=10000)],
        bids=[OrderBookLevel(price=12.59, volume=10000)],
        updated_at="2026-12-01 10:15:00",
    )
    orders = runner.evaluate({"000001": q}, can_trade=True, daily_bars_map={"000001": hist_bars})
    assert len(orders) == 1
    assert orders[0].status == OrderStatus.FILLED
    assert "弱转强" in orders[0].strategy_name

    # Duplicate trigger on same trade date should be suppressed
    runner.COOLDOWN_SEC = 0
    orders2 = runner.evaluate({"000001": q}, can_trade=True, daily_bars_map={"000001": hist_bars})
    assert len(orders2) == 0

    # Backtest with WEAK_TO_STRONG
    bt_bars = _make_trend_pullback_bars() + [
        _bar("2026-11-05", 13.25, 13.80, 13.10, 13.70, 210000),
        _bar("2026-11-06", 13.60, 13.65, 12.70, 12.75, 190000),
    ]
    res = run_backtest(
        BacktestRequest(stock_code="600519", strategy_type="WEAK_TO_STRONG", days=30),
        bt_bars,
        short_name="贵州茅台",
    )
    assert res.strategy_type == "WEAK_TO_STRONG"
    assert len(res.signals) >= 1
    assert res.signals[0].side == "BUY"
    assert "弱转强" in res.signals[0].reason


def test_api_weak_to_strong_and_default_domain(tmp_path: Path):
    cfg = Settings(db_path=tmp_path / "api_w2s.db")
    assert cfg.site_url == "https://zhitong8888.bond"
    app = create_app(
        db_path=tmp_path / "api_w2s.db",
        network_enabled=False,
        enable_background_loop=False,
        auth_required=False,
    )
    with TestClient(app) as client:
        resp = client.get("/api/screener/weak-to-strong", params={"pattern": "ALL", "min_score": 45})
        assert resp.status_code == 200
        data = resp.json()
        assert data["pattern"] == "ALL"
        assert "pattern_counts" in data
        assert "items" in data
        assert data["total_scanned"] > 0

        # 20-day sector heat matrix endpoint
        sh_resp = client.get("/api/screener/sector-heat", params={"days": 20, "sort_by": "rebound"})
        assert sh_resp.status_code == 200
        sh = sh_resp.json()
        assert len(sh["dates"]) >= 10
        assert len(sh["sectors"]) >= 10
        for row in sh["sectors"]:
            assert 0.0 <= row["close_heat"] <= 100.0
            assert len(row["scores"]) == len(sh["dates"])

        # Snapshot persistence + next-day review endpoint
        db = app.state.ctx.db
        inserted = db.save_w2s_snapshot(
            "2026-12-06",
            "2026-12-06 10:30:00",
            [
                {
                    "stock_code": "600519",
                    "short_name": "贵州茅台",
                    "board": "主板",
                    "industry": "食品饮料",
                    "pattern_type": "TREND_PULLBACK",
                    "pattern_label": "趋势止跌转强",
                    "score": 84,
                    "strength_grade": "S",
                    "last_price": 1400.0,
                    "change_pct": 4.2,
                    "reasons": ["缩量回踩后放量收复"],
                }
            ],
        )
        assert inserted == 1
        # Second save on same date/code must not overwrite frozen snapshot_price
        inserted2 = db.save_w2s_snapshot(
            "2026-12-06",
            "2026-12-06 15:00:00",
            [
                {
                    "stock_code": "600519",
                    "short_name": "贵州茅台",
                    "pattern_type": "TREND_PULLBACK",
                    "pattern_label": "趋势止跌转强",
                    "score": 90,
                    "last_price": 1500.0,
                }
            ],
        )
        assert inserted2 == 0
        rev_resp = client.get("/api/screener/weak-to-strong/review", params={"date": "2026-12-06"})
        assert rev_resp.status_code == 200
        rev = rev_resp.json()
        assert rev["trade_date"] == "2026-12-06"
        assert rev["total_count"] == 1
        assert rev["items"][0]["snapshot_price"] == 1400.0
