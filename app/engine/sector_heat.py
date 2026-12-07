from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time
from typing import Any, Optional

from app.engine.market_feed import MarketDataManager
from app.storage import now_str


# 18 liquid A-share industry ETFs covering core Shenwan Level-1 sectors
SECTOR_BENCHMARKS: list[dict[str, str]] = [
    {"sector": "食品饮料", "etf_code": "512690", "etf_name": "酒ETF", "keywords": "白酒,食品,饮料,消费"},
    {"sector": "半导体", "etf_code": "512480", "etf_name": "半导体ETF", "keywords": "半导体,芯片,集成电路"},
    {"sector": "通信", "etf_code": "515880", "etf_name": "通信ETF", "keywords": "通信,光模块,算力,5G"},
    {"sector": "计算机", "etf_code": "512720", "etf_name": "计算机ETF", "keywords": "计算机,软件,AI,信创"},
    {"sector": "电力设备", "etf_code": "516160", "etf_name": "新能源ETF", "keywords": "新能源,电池,锂电,电力"},
    {"sector": "光伏", "etf_code": "515790", "etf_name": "光伏ETF", "keywords": "光伏,硅料,逆变器"},
    {"sector": "医药生物", "etf_code": "512010", "etf_name": "医药ETF", "keywords": "医药,创新药,医疗"},
    {"sector": "银行", "etf_code": "512800", "etf_name": "银行ETF", "keywords": "银行,国有大行"},
    {"sector": "非银金融", "etf_code": "512880", "etf_name": "证券ETF", "keywords": "证券,券商,保险,金融"},
    {"sector": "有色金属", "etf_code": "512400", "etf_name": "有色ETF", "keywords": "有色,黄金,铜,稀土"},
    {"sector": "煤炭", "etf_code": "515220", "etf_name": "煤炭ETF", "keywords": "煤炭,能源,高股息"},
    {"sector": "国防军工", "etf_code": "512660", "etf_name": "军工ETF", "keywords": "军工,航空,航天,船舶"},
    {"sector": "汽车", "etf_code": "516110", "etf_name": "汽车ETF", "keywords": "汽车,智能驾驶,整车"},
    {"sector": "传媒", "etf_code": "512980", "etf_name": "传媒ETF", "keywords": "传媒,游戏,影视"},
    {"sector": "房地产", "etf_code": "512200", "etf_name": "房地产ETF", "keywords": "地产,房地产,物业"},
    {"sector": "钢铁", "etf_code": "515210", "etf_name": "钢铁ETF", "keywords": "钢铁,特钢"},
    {"sector": "家用电器", "etf_code": "159996", "etf_name": "家电ETF", "keywords": "家电,白电"},
    {"sector": "农林牧渔", "etf_code": "159825", "etf_name": "农业ETF", "keywords": "农业,猪肉,养殖,种业"},
]


class SectorHeatService:
    """Computes a 20-trading-day 0-100 cross-sectional sector rotation heat matrix."""

    CACHE_TTL_SEC = 600.0  # 10 minutes

    def __init__(self, feed: MarketDataManager) -> None:
        self.feed = feed
        self._lock = threading.RLock()
        self._cached_at: float = 0.0
        self._cached_matrix: Optional[dict[str, Any]] = None

    def get_heat_matrix(
        self,
        *,
        days: int = 20,
        as_of_date: str = "",
        sort_by: str = "heat",
        keyword: str = "",
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        req_days = max(10, min(30, int(days)))
        now_ts = time.time()

        base: Optional[dict[str, Any]] = None
        with self._lock:
            if (
                not force_refresh
                and self._cached_matrix is not None
                and (now_ts - self._cached_at) < self.CACHE_TTL_SEC
            ):
                base = self._cached_matrix

        if base is None:
            base = self._build_matrix(window_days=max(25, req_days + 5))
            with self._lock:
                self._cached_matrix = base
                self._cached_at = now_ts

        all_dates: list[str] = list(base["dates"])
        if not all_dates:
            return {
                "dates": [],
                "available_dates": [],
                "as_of_date": "",
                "total_sectors": 0,
                "rebound_count": 0,
                "updated_at": base["updated_at"],
                "sectors": [],
            }

        # Resolve as_of_date within available trading dates
        available_dates = all_dates[-min(15, len(all_dates)) :]
        target_date = as_of_date.strip() if as_of_date else all_dates[-1]
        if target_date not in all_dates:
            target_date = all_dates[-1]
        end_idx = all_dates.index(target_date)
        start_idx = max(0, end_idx - req_days + 1)
        window_dates = all_dates[start_idx : end_idx + 1]

        kw = (keyword or "").strip().lower()
        rows: list[dict[str, Any]] = []
        rebound_count = 0

        for sec in base["sectors"]:
            if kw and kw not in sec["sector"].lower() and kw not in sec["keywords"].lower():
                continue
            full_scores: list[float] = sec["all_scores"]
            full_chgs: list[float] = sec["all_changes"]
            scores = full_scores[start_idx : end_idx + 1]
            chgs = full_chgs[start_idx : end_idx + 1]
            close_heat = scores[-1] if scores else 50.0
            prev5_heat = scores[-6] if len(scores) >= 6 else scores[0]
            delta_5d = round(close_heat - prev5_heat, 1)
            min_prior_5 = min(scores[-6:-1]) if len(scores) >= 6 else min(scores[:-1] or [50.0])

            if min_prior_5 <= 38.0 and (close_heat >= 52.0 or delta_5d >= 18.0):
                rebound_tag = "冰点转强"
                rebound_count += 1
            elif close_heat >= 70.0:
                rebound_tag = "主线强势"
            elif close_heat <= 25.0:
                rebound_tag = "冰点蓄势"
            elif delta_5d <= -20.0:
                rebound_tag = "高位退潮"
            else:
                rebound_tag = "温和轮动"

            rows.append(
                {
                    "sector": sec["sector"],
                    "etf_code": sec["etf_code"],
                    "etf_name": sec["etf_name"],
                    "keywords": sec["keywords"],
                    "close_heat": close_heat,
                    "delta_5d": delta_5d,
                    "latest_change_pct": chgs[-1] if chgs else 0.0,
                    "rebound_tag": rebound_tag,
                    "scores": scores,
                    "changes": chgs,
                }
            )

        if sort_by == "rebound":
            rows.sort(
                key=lambda r: (1 if r["rebound_tag"] == "冰点转强" else 0, r["delta_5d"], r["close_heat"]),
                reverse=True,
            )
        elif sort_by == "delta_5d":
            rows.sort(key=lambda r: (r["delta_5d"], r["close_heat"]), reverse=True)
        else:
            rows.sort(key=lambda r: (r["close_heat"], r["delta_5d"]), reverse=True)

        return {
            "dates": window_dates,
            "available_dates": available_dates,
            "as_of_date": target_date,
            "total_sectors": len(rows),
            "rebound_count": rebound_count,
            "updated_at": base["updated_at"],
            "sectors": rows,
        }

    def _build_matrix(self, window_days: int = 30) -> dict[str, Any]:
        fetch_days = window_days + 10
        bars_by_sector: dict[str, list[dict[str, Any]]] = {}

        def _fetch_one(item: dict[str, str]) -> tuple[str, list[dict[str, Any]]]:
            try:
                bars = self.feed.fetch_daily_kline(item["etf_code"], days=fetch_days)
                return item["sector"], bars or []
            except Exception:
                return item["sector"], []

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_fetch_one, item) for item in SECTOR_BENCHMARKS]
            for fut in as_completed(futs):
                sec_name, bars = fut.result()
                if bars:
                    bars_by_sector[sec_name] = sorted(bars, key=lambda b: str(b.get("trade_date") or ""))

        if not bars_by_sector:
            return {"dates": [], "updated_at": now_str(), "sectors": []}

        # Build unified date axis from the most common recent dates
        date_counts: dict[str, int] = {}
        for bars in bars_by_sector.values():
            for b in bars:
                d = str(b.get("trade_date") or "")
                if d:
                    date_counts[d] = date_counts.get(d, 0) + 1
        min_cov = max(1, len(bars_by_sector) // 2)
        common_dates = sorted(d for d, cnt in date_counts.items() if cnt >= min_cov)[-window_days:]
        if not common_dates:
            return {"dates": [], "updated_at": now_str(), "sectors": []}

        # Compute raw daily momentum score per sector per date
        raw_map: dict[str, dict[str, float]] = {}
        chg_map: dict[str, dict[str, float]] = {}

        for item in SECTOR_BENCHMARKS:
            sec = item["sector"]
            bars = bars_by_sector.get(sec)
            if not bars:
                continue
            by_date = {str(b["trade_date"]): b for b in bars}
            ordered_dates = [str(b["trade_date"]) for b in bars]
            date_to_idx = {d: i for i, d in enumerate(ordered_dates)}

            raw_map[sec] = {}
            chg_map[sec] = {}
            for d in common_dates:
                idx = date_to_idx.get(d)
                if idx is None:
                    raw_map[sec][d] = 0.0
                    chg_map[sec][d] = 0.0
                    continue
                b = bars[idx]
                c_now = float(b.get("close") or 0.0)
                c_prev = float(bars[idx - 1].get("close") or 0.0) if idx >= 1 else c_now
                day_chg = ((c_now - c_prev) / c_prev * 100.0) if c_prev > 0 else float(b.get("change_pct") or 0.0)

                c_3ago = float(bars[idx - 3].get("close") or 0.0) if idx >= 3 else c_prev
                ret_3d = ((c_now - c_3ago) / c_3ago * 100.0) if c_3ago > 0 else day_chg

                vol_now = max(0.0, float(b.get("volume") or 0.0))
                prev_vols = [max(0.0, float(bars[j].get("volume") or 0.0)) for j in range(max(0, idx - 5), idx)]
                avg_v = (sum(prev_vols) / len(prev_vols)) if prev_vols else 0.0
                vol_boost = max(-1.0, min(2.0, (vol_now / avg_v) - 1.0)) if avg_v > 0 else 0.0

                raw_val = 0.52 * day_chg + 0.35 * ret_3d + 0.13 * (vol_boost * 2.0)
                raw_map[sec][d] = raw_val
                chg_map[sec][d] = round(day_chg, 2)

        # Cross-sectional percentile + absolute strength -> 0.0..100.0 heat score
        active_secs = [item for item in SECTOR_BENCHMARKS if item["sector"] in raw_map]
        scores_by_sec: dict[str, list[float]] = {item["sector"]: [] for item in active_secs}
        changes_by_sec: dict[str, list[float]] = {item["sector"]: [] for item in active_secs}

        m = len(active_secs)
        for d in common_dates:
            ranked = sorted(active_secs, key=lambda it: raw_map[it["sector"]][d])
            rank_pos = {it["sector"]: i for i, it in enumerate(ranked)}
            for it in active_secs:
                s = it["sector"]
                raw_v = raw_map[s][d]
                r_score = (rank_pos[s] / max(1, m - 1)) * 74.0
                abs_norm = max(0.0, min(1.0, (raw_v + 3.0) / 6.0)) * 26.0
                heat = round(max(0.0, min(100.0, r_score + abs_norm)), 1)
                scores_by_sec[s].append(heat)
                changes_by_sec[s].append(chg_map[s][d])

        sectors_out = [
            {
                "sector": it["sector"],
                "etf_code": it["etf_code"],
                "etf_name": it["etf_name"],
                "keywords": it["keywords"],
                "all_scores": scores_by_sec[it["sector"]],
                "all_changes": changes_by_sec[it["sector"]],
            }
            for it in active_secs
        ]
        return {
            "dates": common_dates,
            "updated_at": now_str(),
            "sectors": sectors_out,
        }
