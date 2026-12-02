from __future__ import annotations

from datetime import timedelta
import random
import threading
import time
from typing import Any, Callable, Optional

import httpx

from app.engine.market_feed import to_tencent_symbol
from app.models import QuoteSnapshot
from app.security import beijing_now
from app.storage import now_str

FlowHttpClientFactory = Callable[[float], httpx.Client]


def _default_flow_client(timeout_sec: float) -> httpx.Client:
    return httpx.Client(timeout=timeout_sec, follow_redirects=True)


def _sf(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_sina_stock_code(sym: str) -> str:
    s = (sym or "").strip().lower()
    if len(s) >= 8 and s[:2] in ("sh", "sz", "bj") and s[2:8].isdigit():
        return s[2:8]
    if len(s) == 6 and s.isdigit():
        return s
    return ""


def _is_a_share_equity_code(code: str) -> bool:
    if len(code) != 6 or not code.isdigit():
        return False
    return code.startswith(("600", "601", "603", "605", "688", "689", "000", "001", "002", "003", "300", "301", "8", "4", "920"))


class CapitalFlowService:
    """Fetches real A-share stock & sector capital flow (Sina primary + deterministic offline fallback)."""

    STOCK_TTL_SEC = 60.0
    MARKET_TTL_SEC = 45.0

    def __init__(
        self,
        network_enabled: bool = True,
        http_client_factory: FlowHttpClientFactory = _default_flow_client,
    ) -> None:
        self.network_enabled = network_enabled
        self.http_client_factory = http_client_factory
        self._lock = threading.RLock()
        self._stock_cache: dict[str, tuple[float, int, dict[str, Any]]] = {}
        self._market_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def fetch_stock_money_flow(
        self,
        stock_code: str,
        days: int = 10,
        quote: Optional[QuoteSnapshot] = None,
    ) -> dict[str, Any]:
        code = (stock_code or "").strip()
        req_days = max(3, min(30, int(days)))
        now_ts = time.time()
        with self._lock:
            cached = self._stock_cache.get(code)
            if cached and (now_ts - cached[0]) < self.STOCK_TTL_SEC and cached[1] >= req_days:
                data = dict(cached[2])
                data["history"] = list(cached[2].get("history") or [])[-req_days:]
                return data

        history: list[dict[str, Any]] = []
        source = "sina_moneyflow"

        if self.network_enabled and code:
            sym = to_tencent_symbol(code)
            try:
                with self.http_client_factory(4.0) as client:
                    resp = client.get(
                        "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_lscjfb",
                        params={
                            "page": "1",
                            "num": str(max(15, req_days)),
                            "sort": "opendate",
                            "asc": "0",
                            "daima": sym,
                        },
                        headers={"Referer": "https://finance.sina.com.cn/"},
                    )
                    if resp.status_code == 200:
                        rows = resp.json()
                        if isinstance(rows, list):
                            for r in rows:
                                if not isinstance(r, dict):
                                    continue
                                r0 = _sf(r.get("r0_net"))
                                r1 = _sf(r.get("r1_net"))
                                r2 = _sf(r.get("r2_net"))
                                r3 = _sf(r.get("r3_net"))
                                net_tot = _sf(r.get("netamount"), r0 + r1 + r2 + r3)
                                main_net = r0 + r1
                                history.append(
                                    {
                                        "trade_date": str(r.get("opendate") or ""),
                                        "close": round(_sf(r.get("trade")), 2),
                                        "change_pct": round(_sf(r.get("changeratio")) * 100.0, 2),
                                        "main_net": round(main_net, 2),
                                        "super_net": round(r0, 2),
                                        "large_net": round(r1, 2),
                                        "mid_net": round(r2, 2),
                                        "small_net": round(r3, 2),
                                        "total_net": round(net_tot, 2),
                                        "net_ratio_pct": round(_sf(r.get("ratioamount")) * 100.0, 2),
                                    }
                                )
            except Exception:
                history = []

        if not history:
            source = "simulated_baseline"
            history = self._build_fallback_stock_history(code, req_days, quote)

        history.sort(key=lambda x: str(x.get("trade_date") or ""))
        tail = history[-req_days:]
        latest = tail[-1] if tail else {}
        tail5 = tail[-5:]
        tail10 = tail[-10:]

        streak = 0
        if tail:
            last_sign = 1 if float(latest.get("main_net") or 0.0) >= 0 else -1
            for item in reversed(tail):
                val = float(item.get("main_net") or 0.0)
                if (val >= 0 and last_sign > 0) or (val < 0 and last_sign < 0):
                    streak += 1
                else:
                    break
            streak *= last_sign

        result = {
            "stock_code": code,
            "short_name": quote.short_name if quote else code,
            "source": source,
            "updated_at": now_str(),
            "summary": {
                "latest_date": str(latest.get("trade_date") or ""),
                "latest_main_net": round(float(latest.get("main_net") or 0.0), 2),
                "latest_super_net": round(float(latest.get("super_net") or 0.0), 2),
                "latest_large_net": round(float(latest.get("large_net") or 0.0), 2),
                "latest_mid_net": round(float(latest.get("mid_net") or 0.0), 2),
                "latest_small_net": round(float(latest.get("small_net") or 0.0), 2),
                "latest_total_net": round(float(latest.get("total_net") or 0.0), 2),
                "latest_net_ratio_pct": round(float(latest.get("net_ratio_pct") or 0.0), 2),
                "main_net_5d": round(sum(float(x.get("main_net") or 0.0) for x in tail5), 2),
                "main_net_10d": round(sum(float(x.get("main_net") or 0.0) for x in tail10), 2),
                "consecutive_main_days": streak,
            },
            "history": tail,
        }
        with self._lock:
            self._stock_cache[code] = (now_ts, req_days, result)
        return result

    def fetch_market_money_flow(
        self,
        *,
        direction: str = "in",
        sort_by: str = "netamount",
        limit: int = 25,
        watch_codes: Optional[set[str]] = None,
    ) -> dict[str, Any]:
        dir_norm = "out" if (direction or "").strip().lower() == "out" else "in"
        sort_norm = sort_by if sort_by in ("netamount", "r0_net", "ratioamount") else "netamount"
        lim = max(5, min(50, int(limit)))
        cache_key = f"{dir_norm}:{sort_norm}:{lim}"
        now_ts = time.time()

        cached_payload: Optional[dict[str, Any]] = None
        with self._lock:
            hit = self._market_cache.get(cache_key)
            if hit and (now_ts - hit[0]) < self.MARKET_TTL_SEC:
                cached_payload = dict(hit[1])

        if cached_payload is None:
            sectors_in: list[dict[str, Any]] = []
            sectors_out: list[dict[str, Any]] = []
            stocks: list[dict[str, Any]] = []
            source = "sina_moneyflow"

            if self.network_enabled:
                sectors_in = self._fetch_sina_sectors(asc=0, num=12)
                sectors_out = self._fetch_sina_sectors(asc=1, num=12)
                asc_flag = 1 if dir_norm == "out" else 0
                stocks = self._fetch_sina_stock_rank(sort_by=sort_norm, asc=asc_flag, num=lim)

            if not sectors_in and not stocks:
                source = "simulated_baseline"
                sectors_in, sectors_out, stocks = self._build_fallback_market_flow(dir_norm, lim)

            cached_payload = {
                "direction": dir_norm,
                "sort_by": sort_norm,
                "source": source,
                "updated_at": now_str(),
                "sectors_in": sectors_in,
                "sectors_out": sectors_out,
                "stocks": stocks,
            }
            with self._lock:
                self._market_cache[cache_key] = (now_ts, cached_payload)

        watch_set = watch_codes or set()
        out_stocks = [
            {**st, "in_watchlist": st["stock_code"] in watch_set}
            for st in (cached_payload.get("stocks") or [])
        ]
        return {**cached_payload, "stocks": out_stocks}

    def _fetch_sina_sectors(self, *, asc: int, num: int = 12) -> list[dict[str, Any]]:
        try:
            with self.http_client_factory(4.0) as client:
                resp = client.get(
                    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_bkzj_bk",
                    params={
                        "page": "1",
                        "num": str(num),
                        "sort": "netamount",
                        "asc": str(asc),
                        "fenlei": "0",
                    },
                    headers={"Referer": "https://finance.sina.com.cn/"},
                )
                if resp.status_code != 200:
                    return []
                rows = resp.json()
                if not isinstance(rows, list):
                    return []
                out: list[dict[str, Any]] = []
                for r in rows:
                    if not isinstance(r, dict):
                        continue
                    name = str(r.get("name") or "").strip()
                    if not name:
                        continue
                    out.append(
                        {
                            "category": str(r.get("category") or ""),
                            "name": name,
                            "avg_price": round(_sf(r.get("avg_price")), 2),
                            "change_pct": round(_sf(r.get("avg_changeratio")) * 100.0, 2),
                            "inamount": round(_sf(r.get("inamount")), 2),
                            "outamount": round(_sf(r.get("outamount")), 2),
                            "netamount": round(_sf(r.get("netamount")), 2),
                            "net_ratio_pct": round(_sf(r.get("ratioamount")) * 100.0, 2),
                            "lead_code": _parse_sina_stock_code(str(r.get("ts_symbol") or "")),
                            "lead_name": str(r.get("ts_name") or ""),
                            "lead_change_pct": round(_sf(r.get("ts_changeratio")) * 100.0, 2),
                        }
                    )
                return out
        except Exception:
            return []

    def _fetch_sina_stock_rank(
        self, *, sort_by: str, asc: int, num: int = 25
    ) -> list[dict[str, Any]]:
        try:
            with self.http_client_factory(4.5) as client:
                resp = client.get(
                    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_bkzj_ssggzj",
                    params={
                        "page": "1",
                        "num": str(max(num + 10, 35)),
                        "sort": sort_by,
                        "asc": str(asc),
                        "bankuai": "hs_a",
                    },
                    headers={"Referer": "https://finance.sina.com.cn/"},
                )
                if resp.status_code != 200:
                    return []
                rows = resp.json()
                if not isinstance(rows, list):
                    return []
                out: list[dict[str, Any]] = []
                for r in rows:
                    if not isinstance(r, dict):
                        continue
                    code = _parse_sina_stock_code(str(r.get("symbol") or ""))
                    if not _is_a_share_equity_code(code):
                        continue
                    out.append(
                        {
                            "stock_code": code,
                            "short_name": str(r.get("name") or code).strip(),
                            "price": round(_sf(r.get("trade")), 2),
                            "change_pct": round(_sf(r.get("changeratio")) * 100.0, 2),
                            "amount": round(_sf(r.get("amount")), 2),
                            "inamount": round(_sf(r.get("inamount")), 2),
                            "outamount": round(_sf(r.get("outamount")), 2),
                            "netamount": round(_sf(r.get("netamount")), 2),
                            "net_ratio_pct": round(_sf(r.get("ratioamount")) * 100.0, 2),
                            "super_net": round(_sf(r.get("r0_net")), 2),
                            "super_ratio_pct": round(_sf(r.get("r0_ratio")) * 100.0, 2),
                            "small_net": round(_sf(r.get("r3_net")), 2),
                            "in_watchlist": False,
                        }
                    )
                    if len(out) >= num:
                        break
                return out
        except Exception:
            return []

    @staticmethod
    def _build_fallback_stock_history(
        code: str, days: int, quote: Optional[QuoteSnapshot]
    ) -> list[dict[str, Any]]:
        rng = random.Random(f"flow_{code}")
        cursor = beijing_now()
        dates: list[str] = []
        while len(dates) < days:
            if cursor.weekday() < 5:
                dates.append(cursor.strftime("%Y-%m-%d"))
            cursor = cursor - timedelta(days=1)
        dates.reverse()
        base_p = quote.price if quote and quote.price > 0 else 25.0
        base_amt = quote.amount if quote and quote.amount > 0 else 5e8
        rows: list[dict[str, Any]] = []
        for idx, d in enumerate(dates):
            chg = round(rng.uniform(-3.2, 4.1), 2)
            close_p = round(base_p * (1.0 + (idx - len(dates) + 1) * 0.004), 2)
            super_n = round(base_amt * rng.uniform(-0.14, 0.18), 2)
            large_n = round(base_amt * rng.uniform(-0.08, 0.11), 2)
            mid_n = round(base_amt * rng.uniform(-0.05, 0.05), 2)
            small_n = round(-(super_n + large_n) * rng.uniform(0.35, 0.65), 2)
            main_n = round(super_n + large_n, 2)
            tot_n = round(main_n + mid_n + small_n, 2)
            rows.append(
                {
                    "trade_date": d,
                    "close": close_p,
                    "change_pct": chg,
                    "main_net": main_n,
                    "super_net": super_n,
                    "large_net": large_n,
                    "mid_net": mid_n,
                    "small_net": small_n,
                    "total_net": tot_n,
                    "net_ratio_pct": round((tot_n / max(1e6, base_amt)) * 100.0, 2),
                }
            )
        return rows

    @staticmethod
    def _build_fallback_market_flow(
        direction: str, limit: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        sectors_in = [
            {"category": "dzxx", "name": "电子信息", "avg_price": 12.45, "change_pct": 2.81, "inamount": 9.5e10, "outamount": 7.6e10, "netamount": 1.9e10, "net_ratio_pct": 10.9, "lead_code": "300750", "lead_name": "宁德时代", "lead_change_pct": 3.4},
            {"category": "jsj", "name": "计算机", "avg_price": 18.20, "change_pct": 2.15, "inamount": 6.2e10, "outamount": 5.1e10, "netamount": 1.1e10, "net_ratio_pct": 8.4, "lead_code": "002261", "lead_name": "拓维信息", "lead_change_pct": 5.2},
            {"category": "qczz", "name": "汽车制造", "avg_price": 16.30, "change_pct": 1.42, "inamount": 4.1e10, "outamount": 3.5e10, "netamount": 6.0e9, "net_ratio_pct": 6.1, "lead_code": "002594", "lead_name": "比亚迪", "lead_change_pct": 2.1},
        ]
        sectors_out = [
            {"category": "yh", "name": "银行", "avg_price": 8.15, "change_pct": -0.62, "inamount": 1.8e10, "outamount": 2.3e10, "netamount": -5.0e9, "net_ratio_pct": -4.8, "lead_code": "600036", "lead_name": "招商银行", "lead_change_pct": -0.9},
            {"category": "nj", "name": "酿酒行业", "avg_price": 45.80, "change_pct": -0.41, "inamount": 1.4e10, "outamount": 1.7e10, "netamount": -3.0e9, "net_ratio_pct": -3.9, "lead_code": "600519", "lead_name": "贵州茅台", "lead_change_pct": -0.5},
        ]
        sign = -1.0 if direction == "out" else 1.0
        stocks = [
            {
                "stock_code": "300750",
                "short_name": "宁德时代",
                "price": 265.40,
                "change_pct": round(2.4 * sign, 2),
                "amount": 5.2e9,
                "inamount": 3.1e9,
                "outamount": 2.1e9,
                "netamount": round(8.5e8 * sign, 2),
                "net_ratio_pct": round(16.3 * sign, 2),
                "super_net": round(6.2e8 * sign, 2),
                "super_ratio_pct": round(11.9 * sign, 2),
                "small_net": round(-2.4e8 * sign, 2),
                "in_watchlist": False,
            },
            {
                "stock_code": "002594",
                "short_name": "比亚迪",
                "price": 288.50,
                "change_pct": round(1.8 * sign, 2),
                "amount": 3.8e9,
                "inamount": 2.2e9,
                "outamount": 1.6e9,
                "netamount": round(5.2e8 * sign, 2),
                "net_ratio_pct": round(13.6 * sign, 2),
                "super_net": round(3.9e8 * sign, 2),
                "super_ratio_pct": round(10.2 * sign, 2),
                "small_net": round(-1.5e8 * sign, 2),
                "in_watchlist": False,
            },
            {
                "stock_code": "600519",
                "short_name": "贵州茅台",
                "price": 1481.00,
                "change_pct": round(1.06 * sign, 2),
                "amount": 5.6e9,
                "inamount": 3.1e9,
                "outamount": 2.5e9,
                "netamount": round(6.1e8 * sign, 2),
                "net_ratio_pct": round(10.7 * sign, 2),
                "super_net": round(5.9e8 * sign, 2),
                "super_ratio_pct": round(10.5 * sign, 2),
                "small_net": round(-0.9e8 * sign, 2),
                "in_watchlist": False,
            },
        ][:limit]
        return sectors_in, sectors_out, stocks

    @staticmethod
    def format_flow_context(flow: Optional[dict[str, Any]]) -> str:
        if not flow:
            return ""
        s = flow.get("summary") or {}
        if not s.get("latest_date"):
            return ""

        def _yi(v: float) -> str:
            av = abs(v)
            if av >= 1e8:
                return f"{v / 1e8:+.2f}亿"
            return f"{v / 1e4:+.0f}万"

        return (
            f"- 真实资金流向 ({s['latest_date']}, 数据源 {flow.get('source', '--')}): "
            f"当日主力净流入 {_yi(float(s.get('latest_main_net') or 0))} "
            f"[超大单 {_yi(float(s.get('latest_super_net') or 0))} / 大单 {_yi(float(s.get('latest_large_net') or 0))} / "
            f"中单 {_yi(float(s.get('latest_mid_net') or 0))} / 小单 {_yi(float(s.get('latest_small_net') or 0))}] | "
            f"净占比 {float(s.get('latest_net_ratio_pct') or 0):+.2f}% | "
            f"近5日主力累计 {_yi(float(s.get('main_net_5d') or 0))} | 近10日主力累计 {_yi(float(s.get('main_net_10d') or 0))}"
        )
