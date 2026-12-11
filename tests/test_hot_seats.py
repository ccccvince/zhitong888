import json
from datetime import date, datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from app.engine import hot_seats
from app.main import create_app

DAY = "2026-12-10"
SEAT = "测试证券杭州湖滨路证券营业部"


def disclosure(code="600001.SH", buy=80000, sell=10000, reason="日换手率达到20%的前5只证券", **fields):
    return {"TRADE_DATE": DAY + " 00:00:00", "SECUCODE": code, "SECURITY_NAME_ABBR": "测试股份",
            "OPERATEDEPT_NAME": SEAT, "ORG_NAME_ABBR": "测试证券湖滨路营业部",
            "EXPLANATION": reason, "ACT_BUY": buy, "ACT_SELL": sell, **fields}


@pytest.fixture(autouse=True)
def as_of(monkeypatch):
    monkeypatch.setattr(hot_seats, "beijing_now", lambda: datetime(2026, 12, 11, 10))


def test_same_day_seat_follow_filters_and_pagination():
    ranked = []
    rows = [
        disclosure(sell=None), disclosure(sell=None, reason="日振幅达到15%的证券"),
        disclosure(buy=None),  # 同席位另一行披露卖出金额
        disclosure("000002.SZ", sell=90000), disclosure("000003.SZ", buy=0, sell=0),
        disclosure("000004.SZ", reason="连续三个交易日内收盘价格涨幅偏离值累计达到20%"),
        disclosure("000005.SZ", OPERATEDEPT_NAME=SEAT + "二部", ORG_NAME_ABBR="其他营业部"),
        disclosure("113001.SH"), disclosure("000006.SZ", TRADE_DATE="2026-12-09"),
        disclosure("000007.SZ"), disclosure("000008.SZ"), disclosure("000009.SZ"),
        disclosure("000009.SZ", buy=200000),  # 同一日的披露金额冲突
    ]

    def transport(req):
        if req.method == "POST":
            code = json.loads(req.content)["srcSecurityCode"]
            ranked.append(code)
            history = [{"calcTime": "2026-12-11", "rank": 1}]
            if code != "SZ000008":
                history.append({"calcTime": DAY, "rank": 50 if code == "SH600001" else 51})
            return httpx.Response(200, json={"code": 0, "data": history})
        params = req.url.params
        if params["pageSize"] == "1":
            assert params["filter"] == "(TRADE_DATE<='2026-12-10')"
            data = [{"TRADE_DATE": DAY}]
        else:
            assert params["filter"] == "(TRADE_DATE='2026-12-10')"
            data = rows[:2] if params["pageNumber"] == "1" else rows[2:]
        return httpx.Response(200, json={"success": True, "result": {"data": data, "pages": 2}})

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        res = hot_seats.scan_seats(client, "测试证券湖滨路营业部", 50)
    assert res["trade_date"] == DAY
    assert res["missing_rank"] == res["conflicting_amounts"] == 1
    assert sorted(ranked) == ["SH600001", "SZ000007", "SZ000008"]
    item, = res["items"]
    assert (item["rank"], item["buy"], item["sell"], item["net_buy"]) == (50, 80000, 10000, 70000)
    assert len(item["reasons"]) == 2


def test_empty_day_upstream_error_and_unpublished_date():
    day = date.fromisoformat(DAY)
    empty = {"code": 9201, "result": None, "success": False}
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=empty))) as client:
        assert hot_seats.scan_seats(client, SEAT, 50, day)["has_disclosures"] is False
        with pytest.raises(ValueError, match="收盘"):
            hot_seats.scan_seats(client, SEAT, 50, date(2026, 12, 11))
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as client:
        with pytest.raises(hot_seats.SeatDataError):
            hot_seats.scan_seats(client, SEAT, 50, day)


def test_hot_seats_api_offline_and_validation(tmp_path):
    app = create_app(db_path=tmp_path / "test.db", network_enabled=False, auth_required=False)
    with TestClient(app) as client:
        url = "/api/screener/hot-seats"
        assert client.get(url, params={"seat": SEAT}).status_code == 503
        assert client.get(url, params={"seat": SEAT, "top_n": 101}).status_code == 422
        assert client.get(url, params={"seat": "  "}).status_code == 422
