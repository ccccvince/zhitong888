from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

import httpx

from app.storage import Database

NewsHttpClientFactory = Callable[[float], httpx.Client]


def _default_news_client(timeout_sec: float) -> httpx.Client:
    return httpx.Client(timeout=timeout_sec)


class NewsIntelService:
    """Lightweight financial news & announcement fetcher with TTL cache and search-key failover."""

    CACHE_TTL_SEC = 600.0

    def __init__(
        self,
        db: Optional[Database] = None,
        network_enabled: bool = True,
        http_client_factory: NewsHttpClientFactory = _default_news_client,
    ) -> None:
        self.db = db
        self.network_enabled = network_enabled
        self.http_client_factory = http_client_factory
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, list[dict[str, str]]]] = {}

    def _get_search_keys(self) -> dict[str, str]:
        if self.db is None:
            return {"bocha_key": "", "tavily_key": "", "serpapi_key": ""}
        return self.db.get_news_search_config()

    def fetch_stock_news(
        self,
        stock_code: str,
        short_name: str = "",
        max_items: int = 5,
    ) -> list[dict[str, str]]:
        """Fetch recent headlines/announcements for an A-share stock without blocking on errors."""
        code = (stock_code or "").strip()
        if not code:
            return []
        now_ts = time.time()
        with self._lock:
            hit = self._cache.get(code)
            if hit and (now_ts - hit[0]) < self.CACHE_TTL_SEC:
                return list(hit[1])[:max_items]

        if not self.network_enabled:
            return []

        items: list[dict[str, str]] = []
        keys = self._get_search_keys()
        query = f"{short_name or code} {code} 股票 公告 新闻".strip()

        # 1. Configured optional search engines (Bocha -> Tavily -> SerpAPI)
        if keys.get("bocha_key"):
            items = self._search_bocha(keys["bocha_key"], query, max_items)
        if not items and keys.get("tavily_key"):
            items = self._search_tavily(keys["tavily_key"], query, max_items)
        if not items and keys.get("serpapi_key"):
            items = self._search_serpapi(keys["serpapi_key"], query, max_items)

        # 2. Zero-config free fallback: EastMoney A-share official announcements
        if not items:
            items = self._fetch_eastmoney_announcements(code, max_items)

        with self._lock:
            self._cache[code] = (now_ts, items)
        return list(items)[:max_items]

    def _search_bocha(self, api_key: str, query: str, max_items: int) -> list[dict[str, str]]:
        try:
            with self.http_client_factory(3.0) as client:
                resp = client.post(
                    "https://api.bochaai.com/v1/web-search",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"query": query, "freshness": "oneWeek", "summary": True, "count": max_items},
                )
                if resp.status_code != 200:
                    return []
                data = resp.json()
                values = ((data.get("data") or {}).get("webPages") or {}).get("value") or []
                out: list[dict[str, str]] = []
                for v in values[:max_items]:
                    title = str(v.get("name") or "").strip()
                    if not title:
                        continue
                    out.append(
                        {
                            "title": title[:120],
                            "date": str(v.get("datePublished") or "")[:10],
                            "source": str(v.get("siteName") or "博查财经")[:30],
                            "url": str(v.get("url") or ""),
                            "snippet": str(v.get("snippet") or v.get("summary") or "")[:160],
                        }
                    )
                return out
        except Exception:
            return []

    def _search_tavily(self, api_key: str, query: str, max_items: int) -> list[dict[str, str]]:
        try:
            with self.http_client_factory(3.0) as client:
                resp = client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": api_key,
                        "query": query,
                        "topic": "news",
                        "days": 7,
                        "max_results": max_items,
                    },
                )
                if resp.status_code != 200:
                    return []
                results = resp.json().get("results") or []
                out: list[dict[str, str]] = []
                for r in results[:max_items]:
                    title = str(r.get("title") or "").strip()
                    if not title:
                        continue
                    out.append(
                        {
                            "title": title[:120],
                            "date": str(r.get("published_date") or "")[:10],
                            "source": "Tavily",
                            "url": str(r.get("url") or ""),
                            "snippet": str(r.get("content") or "")[:160],
                        }
                    )
                return out
        except Exception:
            return []

    def _search_serpapi(self, api_key: str, query: str, max_items: int) -> list[dict[str, str]]:
        try:
            with self.http_client_factory(3.0) as client:
                resp = client.get(
                    "https://serpapi.com/search.json",
                    params={"q": query, "tbm": "nws", "num": max_items, "api_key": api_key, "hl": "zh-cn"},
                )
                if resp.status_code != 200:
                    return []
                results = resp.json().get("news_results") or []
                out: list[dict[str, str]] = []
                for r in results[:max_items]:
                    title = str(r.get("title") or "").strip()
                    if not title:
                        continue
                    out.append(
                        {
                            "title": title[:120],
                            "date": str(r.get("date") or "")[:16],
                            "source": str(r.get("source") or "SerpAPI")[:30],
                            "url": str(r.get("link") or ""),
                            "snippet": str(r.get("snippet") or "")[:160],
                        }
                    )
                return out
        except Exception:
            return []

    def _fetch_eastmoney_announcements(self, code: str, max_items: int) -> list[dict[str, str]]:
        try:
            with self.http_client_factory(2.5) as client:
                resp = client.get(
                    "https://np-anotice-stock.eastmoney.com/api/security/ann",
                    params={
                        "sr": "-1",
                        "page_size": max_items,
                        "page_index": "1",
                        "ann_type": "A",
                        "client_source": "web",
                        "stock_list": code,
                    },
                    headers={"Referer": "https://data.eastmoney.com/"},
                )
                if resp.status_code != 200:
                    return []
                rows = ((resp.json().get("data") or {}).get("list")) or []
                out: list[dict[str, str]] = []
                for row in rows[:max_items]:
                    title = str(row.get("title") or "").strip()
                    if not title:
                        continue
                    art_code = str(row.get("art_code") or "").strip()
                    notice_date = str(row.get("notice_date") or row.get("display_time") or "")[:10]
                    url = f"https://data.eastmoney.com/notices/detail/{code}/{art_code}.html" if art_code else ""
                    out.append(
                        {
                            "title": title[:120],
                            "date": notice_date,
                            "source": "公司公告",
                            "url": url,
                            "snippet": "",
                        }
                    )
                return out
        except Exception:
            return []

    @staticmethod
    def format_news_context(items: list[dict[str, str]]) -> str:
        if not items:
            return ""
        lines = ["- 近期公告/舆情动态:"]
        for it in items[:5]:
            dt = f"[{it['date']}] " if it.get("date") else ""
            src = f"({it['source']}) " if it.get("source") else ""
            snip = f" — {it['snippet']}" if it.get("snippet") else ""
            lines.append(f"  * {dt}{src}{it['title']}{snip}")
        return "\n".join(lines)
