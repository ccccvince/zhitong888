"""盘后热股龙虎榜：在同一披露日匹配营业部成交和个股人气排名。"""
from __future__ import annotations

import math
import re
from datetime import date, timedelta

import httpx

from app.security import beijing_now

_DETAIL_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_RANK_URL = "https://emappdata.eastmoney.com/stockrank/getHisList"
_COLUMNS = (
    "TRADE_DATE,SECUCODE,SECURITY_NAME_ABBR,OPERATEDEPT_NAME,ORG_NAME_ABBR,"
    "ACT_BUY,ACT_SELL,EXPLANATION"
)
# 人气榜的沪深 A 股代码。过滤同在龙虎榜明细里的可转债、基金和 B 股。
_A_SHARE = re.compile(r"(?:6\d{5}\.SH|[03]\d{5}\.SZ)")
_MULTI_DAY = re.compile(r"连续|累计|累积|期间|[三五十235]个?交易日|[三五十235]日内")


class SeatDataError(Exception):
    pass


def _report_page(client, trade_filter, columns, size, page=1):
    response = client.get(_DETAIL_URL, params={
        "reportName": "RPT_OPERATEDEPT_TRADE_DETAILSNEW", "columns": columns,
        "filter": trade_filter, "pageSize": size, "pageNumber": page,
        "sortColumns": "TRADE_DATE" if size == 1 else "SECURITY_CODE,OPERATEDEPT_CODE,EXPLANATION",
        "sortTypes": "-1" if size == 1 else "1,1,1", "source": "WEB", "client": "WEB",
    })
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") == 9201:
        return [], 0
    if payload.get("success") is not True:
        raise SeatDataError("东方财富龙虎榜数据暂不可用")
    result = payload["result"]
    if not isinstance(result["data"], list):
        raise SeatDataError("龙虎榜分页数据格式异常")
    return result["data"], int(result["pages"])


def _daily_rank(client, secucode, day):
    code, market = secucode.split(".")
    response = client.post(_RANK_URL, json={
        "appId": "appId01", "globalId": "786e4c21-70dc-435a-93bb-38",
        "marketType": "", "srcSecurityCode": market + code,
    })
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != 0 or not isinstance(payload.get("data"), list):
        raise SeatDataError("东方财富历史人气榜数据暂不可用")
    for entry in payload["data"]:
        if entry["calcTime"] == day:
            rank = int(entry["rank"])
            return rank if rank > 0 else None
    return None


def _seat_positions(rows, day, seat):
    positions = {}
    for row in rows:
        secucode = row["SECUCODE"]
        branch = row["OPERATEDEPT_NAME"] or ""
        reason = row["EXPLANATION"] or ""
        if (row["TRADE_DATE"][:10] != day or not _A_SHARE.fullmatch(secucode)
                or not branch.endswith(("营业部", "分公司"))
                or seat not in (branch, row["ORG_NAME_ABBR"])
                or not reason or _MULTI_DAY.search(reason)):
            continue
        position = positions.setdefault((secucode, branch), {
            "stock_code": secucode[:6], "short_name": row["SECURITY_NAME_ABBR"],
            "seat": branch, "buy": set(), "sell": set(), "reasons": set(),
        })
        for side, field in (("buy", "ACT_BUY"), ("sell", "ACT_SELL")):
            if row[field] is not None:
                value = float(row[field])
                if not math.isfinite(value) or value < 0:
                    raise SeatDataError("龙虎榜席位金额异常")
                position[side].add(value)
        position["reasons"].add(reason)
    return positions


def scan_seats(client: httpx.Client, seat: str, top_n: int, requested_day: date | None = None):
    now = beijing_now()
    cutoff = now.date() if now.hour >= 15 else now.date() - timedelta(days=1)
    if requested_day and requested_day > cutoff:
        raise ValueError("请选择已经收盘的日期")
    try:
        if requested_day is None:
            latest, _ = _report_page(client, f"(TRADE_DATE<='{cutoff}')", "TRADE_DATE", 1)
            if not latest:
                raise SeatDataError("暂未取得最近一次龙虎榜披露日期")
            requested_day = date.fromisoformat(latest[0]["TRADE_DATE"][:10])
        day = requested_day.isoformat()
        date_filter = f"(TRADE_DATE='{day}')"
        rows, pages = _report_page(client, date_filter, _COLUMNS, 1000)
        for page in range(2, pages + 1):
            more, _ = _report_page(client, date_filter, _COLUMNS, 1000, page)
            if not more:
                raise SeatDataError("龙虎榜分页数据不完整，请重新扫描")
            rows.extend(more)

        items = []
        missing_rank = 0
        conflicting_amounts = 0
        for (secucode, _), position in _seat_positions(rows, day, seat).items():
            buys, sells = position["buy"] - {0}, position["sell"] - {0}
            # 同一股票和席位可因多个原因重复出现，也可能分两行披露买、卖。
            if len(buys) > 1 or len(sells) > 1:
                conflicting_amounts += 1
                continue
            buy, sell = next(iter(buys), 0), next(iter(sells), 0)
            if buy <= sell:
                continue
            rank = _daily_rank(client, secucode, day)
            if rank is None:
                missing_rank += 1
            elif rank <= top_n:
                items.append({**position, "buy": buy, "sell": sell if position["sell"] else None,
                              "net_buy": round(buy - sell, 2),
                              "rank": rank, "reasons": sorted(position["reasons"])})
        return {"trade_date": day, "seat": seat, "top_n": top_n,
                "has_disclosures": bool(rows), "missing_rank": missing_rank,
                "conflicting_amounts": conflicting_amounts,
                "items": sorted(items, key=lambda item: (item["rank"], item["stock_code"]))}
    except (httpx.HTTPError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise SeatDataError("东方财富行情请求失败或数据格式异常，请稍后重试") from exc
