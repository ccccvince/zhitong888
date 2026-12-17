from __future__ import annotations

import json
import re
import socket
import time
from collections import Counter
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

import httpx

from app.config import settings
from app.engine.market_feed import (
    classify_board,
    compute_macd_series,
    compute_sma_series,
    is_limit_up_bar,
)
from app.engine.quant_factors import compute_default_sniper_points, compute_quant_factors
from app.engine.money_flow import CapitalFlowService
from app.engine.news_intel import NewsIntelService
from app.engine.strategy_playbooks import get_playbook
from app.models import (
    AIActionDraft,
    AIAskRequest,
    AIAskResponse,
    AIConfigTestRequest,
    AIConfigUpdateRequest,
    AIConfigView,
    AIDecisionDashboard,
    AIHealthCheckResponse,
    AlertRuleRequest,
    AutoStrategyRuleRequest,
    BacktestRequest,
    LimitUpScreenResponse,
    PositionRecord,
    QuoteSnapshot,
)
from app.security import is_private_or_reserved_host
from app.storage import Database, now_str

TcpProbeFn = Callable[[str, int, float], tuple[bool, Optional[float], str]]
HttpClientFactory = Callable[[float], httpx.Client]


DEFAULT_AI_SYSTEM_PROMPT = (
    "你是严谨、客观的 A 股智能盯盘与量化投研副驾驶。请严格遵守以下准则：\n"
    "1. 仅基于系统提供的客观行情、五档盘口、已算出的多因子技术指标（均线/MACD/布林带/唐奇安/ATR/VCP/KDJ/ADX/OBV/MFI）、涨停统计与模拟账户数据进行分析，严禁编造未提供的价格或新闻。\n"
    "2. 结合 A 股 T+1 交收、涨跌幅（主板10%/双创20%/北交所30%）、100 股整数倍委托及滑点成本给出建议与明确风险提示，不作收益保证。\n"
    "3. 回答简洁、结构化（使用简短分点与加粗结论）。\n"
    "4. 如用户需求明确涉及诊股决策仪表盘、跑回测、建自动策略、加预警或预填下单参数，可在回答末尾附带一个合法的 ```json 代码块（可含 \"drafts\" 与可选 \"dashboard\"）：\n"
    "   - drafts 中 kind 可选: BACKTEST / STRATEGY / ALERT / ORDER_PREFILL。\n"
    "   - dashboard（个股诊断时强烈建议输出）含: decision_signal(\"BUY\"|\"WATCH\"|\"SELL\"), sentiment_score(0-100整数), trend_label(\"看多\"|\"震荡\"|\"看空\"), "
    "one_sentence(一句话核心结论), no_position_advice(空仓建议), has_position_advice(持仓建议), risk_alerts(数组), positive_catalysts(数组), "
    "sniper_points({ideal_buy, secondary_buy, stop_loss, take_profit} 具体正数价格)。\n"
    "   - 仅给出参数草稿供用户点击确认，不可声称已自动成交。"
)


def mask_api_key(raw_key: str) -> str:
    key = (raw_key or "").strip()
    if not key:
        return "未设置"
    if len(key) <= 8:
        return key[:2] + "****"
    return f"{key[:4]}...{key[-4:]}"


SUPPORTED_AI_FORMATS = ("openai_chat", "openai_responses", "anthropic_messages")
_FORBIDDEN_HEADER_NAMES = {"host", "content-length", "transfer-encoding", "connection"}


def normalize_ai_format(raw_fmt: str | None) -> str:
    fmt = (raw_fmt or "openai_chat").strip().lower()
    return fmt if fmt in SUPPORTED_AI_FORMATS else "openai_chat"


def parse_custom_headers(raw_headers: str | None) -> dict[str, str]:
    """Parse optional custom HTTP headers from JSON object text or 'Key: Value' lines."""
    text = (raw_headers or "").strip()
    if not text:
        return {}
    headers: dict[str, str] = {}
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"自定义请求头 JSON 格式无效: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("自定义请求头必须是 JSON 对象（键值对）或每行一条 Header: Value")
        items = parsed.items()
    else:
        items = []
        for idx, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if ":" not in stripped:
                raise ValueError(f"自定义请求头第 {idx} 行缺少冒号分隔符（示例: X-Custom-Auth: token）")
            k, v = stripped.split(":", 1)
            items.append((k, v))

    for raw_k, raw_v in items:
        k = str(raw_k or "").strip()
        v = str(raw_v or "").strip()
        if not k:
            continue
        if any(ch in k or ch in v for ch in ("\r", "\n", "\x00")):
            raise ValueError(f"自定义请求头 {k!r} 包含非法控制字符")
        if not re.fullmatch(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+", k):
            raise ValueError(f"自定义请求头名称无效: {k!r}")
        if k.lower() in _FORBIDDEN_HEADER_NAMES:
            continue
        headers[k] = v
    return headers


def parse_ai_endpoint(
    raw_base_url: str,
    allow_private: bool = True,
    resolve_dns: bool = False,
    api_format: str = "openai_chat",
) -> dict[str, Any]:
    """Validate and normalize any custom AI endpoint, preserving custom paths or exact '#' URLs."""
    raw_input = (raw_base_url or "").strip()
    exact_mode = raw_input.endswith("#")
    cleaned = raw_input.rstrip("#").strip().rstrip("/")
    if not cleaned:
        raise ValueError("AI 接口地址不能为空")
    if "://" not in cleaned:
        raise ValueError("AI 接口地址必须包含协议头（如 http:// 或 https://）")

    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError("AI 接口仅支持 http:// 或 https:// 协议")

    host = parts.hostname
    if not host:
        raise ValueError("未能解析出有效的主机名或 IP")

    if not allow_private and is_private_or_reserved_host(host, resolve_dns=resolve_dns):
        raise ValueError(f"安全限制：公开环境不允许访问本机或内网 AI 地址 ({host})，请填写公网 HTTPS 接口")

    try:
        explicit_port = parts.port
    except ValueError as exc:
        raise ValueError("AI 接口端口号无效（范围需为 1~65535）") from exc

    port = explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
    if port < 1 or port > 65535:
        raise ValueError("AI 接口端口号超出有效范围 (1~65535)")

    fmt = normalize_ai_format(api_format)
    path = (parts.path or "").rstrip("/")

    if exact_mode:
        exact_url = f"{scheme}://{parts.netloc}{path}"
        parent_path = path.rsplit("/", 1)[0] if "/" in path.lstrip("/") else ""
        models_ep = f"{scheme}://{parts.netloc}{parent_path}/models"
        return {
            "api_format": fmt,
            "exact_endpoint": True,
            "scheme": scheme,
            "host": host,
            "port": port,
            "base_path": path or "/",
            "base_url": f"{exact_url}#",
            "chat_endpoint": exact_url,
            "models_endpoint": models_ep,
        }

    for suffix in ("/chat/completions", "/responses", "/messages", "/models"):
        if path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    if not path:
        path = "/v1"

    norm_base = f"{scheme}://{parts.netloc}{path}"
    chat_suffix = {
        "openai_chat": "/chat/completions",
        "openai_responses": "/responses",
        "anthropic_messages": "/messages",
    }[fmt]
    return {
        "api_format": fmt,
        "exact_endpoint": False,
        "scheme": scheme,
        "host": host,
        "port": port,
        "base_path": path,
        "base_url": norm_base,
        "chat_endpoint": f"{norm_base}{chat_suffix}",
        "models_endpoint": f"{norm_base}/models",
    }


def default_tcp_probe(host: str, port: int, timeout_sec: float = 3.0) -> tuple[bool, Optional[float], str]:
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=max(0.5, min(timeout_sec, 5.0))):
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return True, latency_ms, f"TCP 端口 {host}:{port} 可达 ({latency_ms}ms)"
    except OSError as exc:
        return False, None, f"TCP 端口 {host}:{port} 连接失败: {exc}"


def _default_http_client(timeout_sec: float, local_direct: bool = False) -> httpx.Client:
    return httpx.Client(timeout=timeout_sec, trust_env=not local_direct)


def _is_local_host(host: str) -> bool:
    h = (host or "").strip().lower()
    return h in ("127.0.0.1", "localhost", "::1") or h.startswith(("192.168.", "10.", "172.16.", "172.17."))


def _parse_pos_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        return round(v, 2) if v > 0 else None
    text = str(val).replace(",", "").strip()
    m = re.search(r"\d+(?:\.\d+)?", text)
    if not m:
        return None
    try:
        v = float(m.group(0))
        return round(v, 2) if v > 0 else None
    except ValueError:
        return None


def _normalize_dashboard_dict(
    raw_dash: dict[str, Any],
    playbook: dict[str, Any],
    factors: Optional[dict[str, Any]],
    stock_quote: Optional[QuoteSnapshot],
) -> AIDecisionDashboard:
    sig_raw = str(raw_dash.get("decision_signal") or raw_dash.get("signal") or "").strip().upper()
    if sig_raw in ("BUY", "买入", "STRONG_BUY", "看多买入"):
        sig = "BUY"
        sig_label = "买入"
    elif sig_raw in ("SELL", "卖出", "REDUCE", "看空卖出"):
        sig = "SELL"
        sig_label = "卖出"
    else:
        sig = "WATCH"
        sig_label = "观望"

    try:
        score = int(round(float(raw_dash.get("sentiment_score") or (factors or {}).get("trend_score") or 50)))
    except Exception:
        score = int((factors or {}).get("trend_score") or 50)
    score = max(0, min(100, score))

    trend_label = str(raw_dash.get("trend_label") or "").strip()
    if not trend_label:
        trend_label = "看多" if score >= 65 else ("看空" if score <= 38 else "震荡")

    ref_p = stock_quote.price if stock_quote and stock_quote.price > 0 else float((factors or {}).get("current_price") or 0.0)
    default_sniper = compute_default_sniper_points(factors or {}, ref_p)
    raw_sniper = raw_dash.get("sniper_points") if isinstance(raw_dash.get("sniper_points"), dict) else {}
    sniper_points: dict[str, Optional[float]] = {}
    for k in ("ideal_buy", "secondary_buy", "stop_loss", "take_profit"):
        sniper_points[k] = _parse_pos_float(raw_sniper.get(k)) or default_sniper.get(k)

    pos_adv = raw_dash.get("position_advice") if isinstance(raw_dash.get("position_advice"), dict) else {}
    no_pos = str(raw_dash.get("no_position_advice") or pos_adv.get("no_position") or "").strip()
    has_pos = str(raw_dash.get("has_position_advice") or pos_adv.get("has_position") or "").strip()
    risks = [str(x).strip() for x in (raw_dash.get("risk_alerts") or []) if str(x).strip()][:5]
    cats = [str(x).strip() for x in (raw_dash.get("positive_catalysts") or []) if str(x).strip()][:5]

    return AIDecisionDashboard(
        decision_signal=sig,  # type: ignore[arg-type]
        signal_label=sig_label,
        sentiment_score=score,
        trend_label=trend_label[:20],
        playbook_id=str(playbook.get("id") or "all_round"),
        playbook_name=str(playbook.get("name") or "综合决策仪表盘"),
        one_sentence=str(raw_dash.get("one_sentence") or "").strip()[:240],
        no_position_advice=no_pos[:220],
        has_position_advice=has_pos[:220],
        risk_alerts=risks,
        positive_catalysts=cats,
        sniper_points=sniper_points,
    )


def _build_factor_dashboard(
    *,
    playbook: dict[str, Any],
    factors: Optional[dict[str, Any]],
    stock_quote: Optional[QuoteSnapshot],
    pos: Optional[PositionRecord] = None,
    one_sentence: str = "",
) -> Optional[AIDecisionDashboard]:
    if not stock_quote and not (factors and factors.get("sufficient_data")):
        return None
    f = factors or {}
    score = int(f.get("trend_score") or 50)
    bias = f.get("bias_ma5_pct")
    if score >= 68 and (bias is None or bias <= 5.5):
        sig, sig_label, trend_label = "BUY", "买入", "看多"
    elif score <= 38 or (bias is not None and bias > 9.0):
        sig, sig_label, trend_label = "SELL", "卖出" if score <= 35 else "观望", "看空" if score <= 35 else "偏热震荡"
        if sig == "WATCH":
            sig_label = "观望"
    else:
        sig, sig_label = "WATCH", "观望"
        trend_label = "偏多震荡" if score >= 55 else "震荡"

    ref_p = stock_quote.price if stock_quote and stock_quote.price > 0 else float(f.get("current_price") or 0.0)
    sniper = compute_default_sniper_points(f, ref_p)

    cats: list[str] = []
    risks: list[str] = []
    if f.get("is_bullish_alignment"):
        cats.append("MA5/MA10/MA20 呈多头排列，中期结构占优")
    if f.get("donchian_signal") == "breakout_20_high":
        cats.append(f"突破近20日唐奇安高点 {f.get('donchian_high_20')}")
    if f.get("boll_squeeze_breakout") or f.get("boll_squeeze"):
        cats.append(f"布林带处于收口/突破状态（带宽 {f.get('boll_bandwidth_pct')}%）")
    if f.get("vcp_contraction_ratio") is not None and float(f["vcp_contraction_ratio"]) < 0.70:
        cats.append(f"VCP 波动收敛显著（收敛比 {f['vcp_contraction_ratio']}）")
    if f.get("obv_trend") == "rising":
        cats.append("OBV 资金能量线呈上升趋势")
    if not cats:
        cats.append(f"当前量比 {f.get('volume_ratio_5d') or '--'}，KDJ 状态：{f.get('kdj_status') or '--'}")

    if bias is not None and float(bias) > 5.0:
        risks.append(f"MA5 乖离率偏高 ({bias:+.2f}%)，严禁盲目追高")
    if f.get("kdj_status") == "超买":
        risks.append(f"KDJ J={f.get('kdj_j')} 进入高位超买区，注意短线冲高回落")
    if f.get("obv_trend") == "falling":
        risks.append("OBV 能量线偏弱走低，需观察成交量能否跟上")
    if f.get("max_drawdown_60_pct") and float(f["max_drawdown_60_pct"]) >= 18.0:
        risks.append(f"近60日最大回撤达 {f['max_drawdown_60_pct']}%，控制单票仓位")
    if not risks:
        risks.append(f"严格以 ATR 止损位 {sniper.get('stop_loss') or '--'} 作为纪律防守底线")

    ideal_b = sniper.get("ideal_buy")
    sec_b = sniper.get("secondary_buy")
    sl = sniper.get("stop_loss")
    tp = sniper.get("take_profit")
    no_pos = (
        f"可重点盯防回踩 {ideal_b or '--'}（次优 {sec_b or '--'}）缩量承接机会，避免高乖离追涨。"
        if sig != "SELL"
        else f"当前结构偏弱/过热，空仓建议保持耐心观望，等待企稳信号或回踩 {sec_b or '--'}。"
    )
    if pos and pos.total_qty > 0:
        has_pos = (
            f"当前持仓 {pos.total_qty}股（成本 {pos.avg_cost:.2f}），建议以 {sl or '--'} 作纪律止损，"
            f"上方关注 {tp or '--'} 分批兑现（T+1可用 {pos.available_qty}股）。"
        )
    else:
        has_pos = f"若已持仓建议背靠 {sl or '--'} 持有防守，突破/上攻至 {tp or '--'} 附近留意止盈兑现。"

    name = stock_quote.short_name if stock_quote else f.get("code", "")
    bias_txt = f"{bias:+.2f}%" if bias is not None else "--"
    summary_line = one_sentence.strip() or (
        f"{name} 综合趋势评分 {score}/100（{f.get('ma_alignment', '震荡')}），"
        f"MA5乖离 {bias_txt}，关键防守 {sl or '--'}。"
    )

    return AIDecisionDashboard(
        decision_signal=sig,  # type: ignore[arg-type]
        signal_label=sig_label,
        sentiment_score=score,
        trend_label=trend_label,
        playbook_id=str(playbook.get("id") or "all_round"),
        playbook_name=str(playbook.get("name") or "综合决策仪表盘"),
        one_sentence=summary_line[:240],
        no_position_advice=no_pos[:220],
        has_position_advice=has_pos[:220],
        risk_alerts=risks[:4],
        positive_catalysts=cats[:4],
        sniper_points=sniper,
    )


def _extract_structured_from_reply(
    raw_text: str,
    playbook: Optional[dict[str, Any]] = None,
    factors: Optional[dict[str, Any]] = None,
    stock_quote: Optional[QuoteSnapshot] = None,
) -> tuple[str, list[AIActionDraft], Optional[AIDecisionDashboard]]:
    """Extract optional trailing ```json {"drafts": [...], "dashboard": {...}} ``` blocks."""
    text = (raw_text or "").strip()
    drafts: list[AIActionDraft] = []
    dashboard: Optional[AIDecisionDashboard] = None
    if not text:
        return "", drafts, None

    pattern = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
    matches = list(pattern.finditer(text))
    cleaned_text = text

    for match in reversed(matches):
        block = match.group(1).strip()
        if not block.startswith("{"):
            continue
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict) or ("drafts" not in parsed and "dashboard" not in parsed):
            continue

        if isinstance(parsed.get("drafts"), list):
            validated: list[AIActionDraft] = []
            for item in parsed["drafts"]:
                if not isinstance(item, dict):
                    continue
                kind = str(item.get("kind") or "").upper()
                payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
                title = str(item.get("title") or kind).strip()[:80]
                summary = str(item.get("summary") or "").strip()[:160]
                norm_payload = _validate_draft_payload(kind, payload)
                if norm_payload is None:
                    continue
                validated.append(
                    AIActionDraft(
                        kind=kind,  # type: ignore[arg-type]
                        title=title or kind,
                        summary=summary,
                        payload=norm_payload,
                    )
                )
            drafts = validated + drafts

        if dashboard is None and isinstance(parsed.get("dashboard"), dict):
            dashboard = _normalize_dashboard_dict(
                parsed["dashboard"],
                playbook or get_playbook("all_round"),
                factors,
                stock_quote,
            )

        cleaned_text = (cleaned_text[: match.start()] + cleaned_text[match.end() :]).strip()

    return cleaned_text, drafts[:4], dashboard


def _extract_drafts_from_reply(raw_text: str) -> tuple[str, list[AIActionDraft]]:
    cleaned_text, drafts, _ = _extract_structured_from_reply(raw_text)
    return cleaned_text, drafts


def _validate_draft_payload(kind: str, payload: dict[str, Any]) -> Optional[dict[str, Any]]:
    try:
        if kind == "BACKTEST":
            req = BacktestRequest(**payload)
            if req.strategy_type == "MA_CROSS" and req.fast_period >= req.slow_period:
                return None
            return req.model_dump()
        if kind == "STRATEGY":
            req = AutoStrategyRuleRequest(**payload)
            if req.order_qty % 100 != 0:
                return None
            if req.strategy_type == "MA_CROSS" and req.fast_period >= req.slow_period:
                return None
            return req.model_dump()
        if kind == "ALERT":
            req = AlertRuleRequest(**payload)
            return req.model_dump()
        if kind == "ORDER_PREFILL":
            code = str(payload.get("stock_code") or "").strip()
            side = str(payload.get("side") or "BUY").upper()
            qty = int(payload.get("quantity") or 100)
            price = float(payload.get("price") or 0.0)
            if len(code) != 6 or not code.isdigit() or side not in ("BUY", "SELL"):
                return None
            qty = max(100, (qty // 100) * 100)
            return {
                "stock_code": code,
                "side": side,
                "price": round(max(0.0, price), 2),
                "quantity": qty,
            }
    except Exception:
        return None
    return None


class AIAssistantService:
    """Universal OpenAI-compatible AI assistant with port/endpoint inspection and A-share quant context."""

    def __init__(
        self,
        db: Database,
        tcp_probe: TcpProbeFn = default_tcp_probe,
        http_client_factory: HttpClientFactory = _default_http_client,
        allow_private_endpoints: bool = True,
    ) -> None:
        self.db = db
        self.tcp_probe = tcp_probe
        self.http_client_factory = http_client_factory
        self.allow_private_endpoints = allow_private_endpoints

    def _open_client(self, host: str, timeout_sec: float) -> httpx.Client:
        if self.http_client_factory is _default_http_client:
            return _default_http_client(timeout_sec, local_direct=_is_local_host(host))
        return self.http_client_factory(timeout_sec)

    def _get_platform_trial_config(self) -> dict[str, Any]:
        return self.db.get_public_ai_config()

    def _has_platform_trial(self) -> bool:
        cfg = self._get_platform_trial_config()
        return bool(
            cfg.get("enabled", True)
            and cfg.get("base_url")
            and cfg.get("model")
        )

    def _get_raw_row(self, user_id: str = "default") -> dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM ai_config WHERE user_id = ?", (user_id,)).fetchone()
            if row:
                return dict(row)
        return {
            "user_id": user_id,
            "provider_name": "Ollama 本地 (默认)",
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "qwen2.5:14b",
            "api_key": "",
            "temperature": 0.3,
            "max_tokens": 1500,
            "timeout_sec": 30,
            "system_prompt": "",
            "enabled": 0,
            "last_check_status": "UNCONFIGURED",
            "last_check_message": "尚未测试连通性",
            "last_checked_at": None,
            "updated_at": now_str(),
        }

    def _row_to_view(self, row: dict[str, Any], user_id: str = "default") -> AIConfigView:
        raw_url = str(row.get("base_url") or "http://127.0.0.1:11434/v1")
        try:
            ep = parse_ai_endpoint(raw_url, allow_private=True)
        except ValueError:
            ep = {
                "scheme": "http",
                "host": "127.0.0.1",
                "port": 11434,
                "base_path": "/v1",
                "base_url": raw_url,
                "chat_endpoint": raw_url.rstrip("/") + "/chat/completions",
                "models_endpoint": raw_url.rstrip("/") + "/models",
            }
        raw_key = str(row.get("api_key") or "")
        pub_cfg = self._get_platform_trial_config()
        trial_limit = int(pub_cfg.get("daily_limit") or 0)
        trial_ok = bool(
            pub_cfg.get("enabled", True)
            and pub_cfg.get("base_url")
            and pub_cfg.get("model")
        )
        trial_rem = 0
        if trial_ok:
            _, trial_rem = self.db.get_platform_ai_usage(user_id, trial_limit)
        return AIConfigView(
            provider_name=str(row.get("provider_name") or "通用 OpenAI 兼容"),
            base_url=ep["base_url"],
            scheme=ep["scheme"],
            host=ep["host"],
            port=ep["port"],
            base_path=ep["base_path"],
            chat_endpoint=ep["chat_endpoint"],
            models_endpoint=ep["models_endpoint"],
            model=str(row.get("model") or "qwen2.5:14b"),
            has_api_key=bool(raw_key.strip()),
            api_key_masked=mask_api_key(raw_key),
            temperature=float(row.get("temperature") if row.get("temperature") is not None else 0.3),
            max_tokens=int(row.get("max_tokens") or 1500),
            timeout_sec=int(row.get("timeout_sec") or 30),
            system_prompt=str(row.get("system_prompt") or ""),
            enabled=bool(row.get("enabled")),
            last_check_status=str(row.get("last_check_status") or "UNCONFIGURED"),
            last_check_message=str(row.get("last_check_message") or ""),
            last_checked_at=row.get("last_checked_at"),
            updated_at=row.get("updated_at"),
            allow_private_endpoints=self.allow_private_endpoints,
            platform_trial_available=trial_ok,
            trial_daily_limit=trial_limit if trial_ok else 0,
            trial_remaining_today=trial_rem,
            platform_trial_model=str(pub_cfg.get("model") or "") if trial_ok else "",
        )

    def get_config_view(self, user_id: str = "default") -> AIConfigView:
        return self._row_to_view(self._get_raw_row(user_id=user_id), user_id=user_id)

    def save_config(self, req: AIConfigUpdateRequest, user_id: str = "default") -> AIConfigView:
        ep = parse_ai_endpoint(
            req.base_url,
            allow_private=self.allow_private_endpoints,
            resolve_dns=not self.allow_private_endpoints,
        )
        existing = self._get_raw_row(user_id=user_id)
        if req.clear_api_key:
            next_key = ""
        elif req.api_key is not None and req.api_key.strip():
            next_key = req.api_key.strip()
        else:
            next_key = str(existing.get("api_key") or "")

        changed_endpoint = (
            ep["base_url"] != existing.get("base_url")
            or req.model.strip() != existing.get("model")
            or next_key != str(existing.get("api_key") or "")
        )
        check_status = "UNCONFIGURED" if changed_endpoint else existing.get("last_check_status", "UNCONFIGURED")
        check_msg = (
            "配置已更新，可点击「测试端口与模型连通」"
            if changed_endpoint
            else existing.get("last_check_message", "")
        )
        checked_at = None if changed_endpoint else existing.get("last_checked_at")

        now = now_str()
        self.db.ensure_user_workspace(user_id)
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE ai_config SET
                    provider_name = ?,
                    base_url = ?,
                    model = ?,
                    api_key = ?,
                    temperature = ?,
                    max_tokens = ?,
                    timeout_sec = ?,
                    system_prompt = ?,
                    enabled = ?,
                    last_check_status = ?,
                    last_check_message = ?,
                    last_checked_at = ?,
                    updated_at = ?
                WHERE user_id = ?
                """,
                (
                    req.provider_name.strip() or "通用 OpenAI 兼容",
                    ep["base_url"],
                    req.model.strip(),
                    next_key,
                    float(req.temperature),
                    int(req.max_tokens),
                    int(req.timeout_sec),
                    req.system_prompt.strip(),
                    1 if req.enabled else 0,
                    check_status,
                    check_msg,
                    checked_at,
                    now,
                    user_id,
                ),
            )
        return self.get_config_view(user_id=user_id)

    def test_connection(
        self, req: Optional[AIConfigTestRequest] = None, user_id: str = "default"
    ) -> AIHealthCheckResponse:
        saved = self._get_raw_row(user_id=user_id)
        use_override = req is not None and any(
            val is not None
            for val in (req.provider_name, req.base_url, req.model, req.api_key)
        )
        raw_base = (req.base_url if (req and req.base_url is not None) else saved["base_url"]) or ""
        provider_name = (
            req.provider_name
            if (req and req.provider_name is not None)
            else saved["provider_name"]
        )
        model_name = (req.model if (req and req.model is not None) else saved["model"]).strip()
        timeout_sec = int(req.timeout_sec if (req and req.timeout_sec is not None) else saved["timeout_sec"])
        probe_chat = bool(req.probe_chat) if req is not None else True

        if req and req.clear_api_key:
            api_key = ""
        elif req and req.api_key is not None and req.api_key.strip():
            api_key = req.api_key.strip()
        else:
            api_key = str(saved.get("api_key") or "")

        ep = parse_ai_endpoint(
            raw_base,
            allow_private=self.allow_private_endpoints,
            resolve_dns=not self.allow_private_endpoints,
        )
        preview_row = {
            **saved,
            "provider_name": provider_name,
            "base_url": ep["base_url"],
            "model": model_name,
            "api_key": api_key,
            "timeout_sec": timeout_sec,
        }
        view = self._row_to_view(preview_row, user_id=user_id)
        checked_at = now_str()

        tcp_ok, tcp_ms, http_status, chat_probe_ok, discovered_models, status, message = self._probe_endpoint(
            ep=ep,
            model_name=model_name,
            api_key=api_key,
            timeout_sec=timeout_sec,
            probe_chat=probe_chat,
        )

        # Always persist check result when testing saved config or same base_url
        if not use_override or ep["base_url"] == saved.get("base_url"):
            with self.db.connect() as conn:
                conn.execute(
                    """
                    UPDATE ai_config SET last_check_status = ?, last_check_message = ?, last_checked_at = ?
                    WHERE user_id = ?
                    """,
                    (status, message, checked_at, user_id),
                )
            view.last_check_status = status
            view.last_check_message = message
            view.last_checked_at = checked_at

        return AIHealthCheckResponse(
            endpoint_info=view,
            tcp_reachable=tcp_ok,
            tcp_latency_ms=tcp_ms,
            http_status=http_status,
            chat_probe_ok=chat_probe_ok,
            discovered_models=discovered_models,
            status=status,
            message=message,
            checked_at=checked_at,
        )

    @staticmethod
    def _build_llm_headers_and_body(
        *,
        api_format: str,
        model_name: str,
        api_key: str,
        sys_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        custom_headers: Optional[dict[str, str]] = None,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        fmt = normalize_ai_format(api_format)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if fmt == "anthropic_messages":
            headers["anthropic-version"] = "2023-06-01"
            if api_key:
                headers["x-api-key"] = api_key
            body: dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": user_prompt}],
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
            }
            if sys_prompt.strip():
                body["system"] = sys_prompt
        elif fmt == "openai_responses":
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            body = {
                "model": model_name,
                "input": user_prompt,
                "max_output_tokens": int(max_tokens),
                "temperature": float(temperature),
            }
            if sys_prompt.strip():
                body["instructions"] = sys_prompt
        else:
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            messages = []
            if sys_prompt.strip():
                messages.append({"role": "system", "content": sys_prompt})
            messages.append({"role": "user", "content": user_prompt})
            body = {
                "model": model_name,
                "messages": messages,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
            }
        if custom_headers:
            headers.update(custom_headers)
        return headers, body

    @staticmethod
    def _extract_llm_text(body: Any, api_format: str) -> str:
        if not isinstance(body, dict):
            return ""
        fmt = normalize_ai_format(api_format)
        if fmt == "anthropic_messages":
            blocks = body.get("content")
            if isinstance(blocks, list):
                texts = [
                    str(b.get("text") or "")
                    for b in blocks
                    if isinstance(b, dict) and b.get("type") in ("text", "output_text", None) and b.get("text")
                ]
                joined = "".join(texts).strip()
                if joined:
                    return joined
        elif fmt == "openai_responses":
            direct = str(body.get("output_text") or "").strip()
            if direct:
                return direct
            out_items = body.get("output")
            if isinstance(out_items, list):
                parts: list[str] = []
                for item in out_items:
                    if not isinstance(item, dict):
                        continue
                    for c in item.get("content") or []:
                        if isinstance(c, dict) and c.get("text"):
                            parts.append(str(c["text"]))
                joined = "".join(parts).strip()
                if joined:
                    return joined

        # Standard OpenAI Chat Completions (and forgiving fallback)
        choices = body.get("choices")
        if isinstance(choices, list) and choices:
            choice0 = choices[0] if isinstance(choices[0], dict) else {}
            msg = choice0.get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                text_parts = [
                    str(p.get("text") or "")
                    for p in content
                    if isinstance(p, dict) and p.get("text")
                ]
                raw_content = "".join(text_parts).strip()
            else:
                raw_content = str(content or "").strip()
            if not raw_content and msg.get("reasoning_content"):
                raw_content = str(msg.get("reasoning_content")).strip()
            if not raw_content and choice0.get("text"):
                raw_content = str(choice0.get("text")).strip()
            if raw_content:
                return raw_content
        return ""

    @staticmethod
    def _extract_discovered_models(m_data: Any) -> list[str]:
        found: list[str] = []
        if isinstance(m_data, dict):
            items = m_data.get("data") if isinstance(m_data.get("data"), list) else m_data.get("models")
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict):
                        mid = it.get("id") or it.get("name") or it.get("model")
                        if mid:
                            found.append(str(mid))
                    elif isinstance(it, str) and it.strip():
                        found.append(it.strip())
        elif isinstance(m_data, list):
            for it in m_data:
                if isinstance(it, dict) and (it.get("id") or it.get("name")):
                    found.append(str(it.get("id") or it.get("name")))
                elif isinstance(it, str) and it.strip():
                    found.append(it.strip())
        # Preserve order while deduplicating cleanly
        dedup: list[str] = []
        seen: set[str] = set()
        for m in found:
            if m not in seen:
                seen.add(m)
                dedup.append(m)
            if len(dedup) >= 60:
                break
        return dedup

    @staticmethod
    def _resolve_fallback_model(
        raw_model: str,
        host: str = "",
        discovered_models: Optional[list[str]] = None,
        error_text: str = "",
    ) -> str:
        """Resolve a human display model name (e.g. DeepSeek-V4.1-Flash-1017) to an actual API model ID."""
        clean = (raw_model or "").strip()
        low = clean.lower()
        candidates = list(discovered_models or [])

        # Parse 'The supported API model names are a, b, but you passed ...' if present in upstream error
        m_sup = re.search(
            r"supported (?:api )?model names? (?:are|is)\s+([^.;(\n]+?)(?:,\s*but\b|\.\s|\s*\(|$)",
            error_text or "",
            re.IGNORECASE,
        )
        if m_sup:
            for item in m_sup.group(1).split(","):
                tok = item.strip().strip("'\"` ")
                if tok and tok not in candidates:
                    candidates.append(tok)

        if clean in candidates:
            return clean
        for c in candidates:
            if c.lower() == low:
                return c

        # Official DeepSeek display-name -> API slug normalization
        if "deepseek" in (host or "").lower() or low.startswith(("deepseek", "ds-")):
            if "flash" in low and (not candidates or "deepseek-flash" in candidates):
                return "deepseek-flash"
            if ("v4-pro" in low or "v4_pro" in low or low.endswith("-pro")) and (
                not candidates or "deepseek-v4-pro" in candidates
            ):
                return "deepseek-v4-pro"
            if ("r1" in low or "reasoner" in low) and (not candidates or "deepseek-reasoner" in candidates):
                return "deepseek-reasoner"

        if candidates:
            req_tokens = [t for t in re.split(r"[^a-z0-9]+", low) if len(t) >= 2]
            best_c = ""
            best_score = 0
            for c in candidates:
                cl = c.lower()
                score = sum(2 if tok in cl else 0 for tok in req_tokens)
                if "flash" in low and "flash" in cl:
                    score += 5
                if "pro" in low and "pro" in cl:
                    score += 5
                if "chat" in low and "chat" in cl:
                    score += 3
                if score > best_score:
                    best_score = score
                    best_c = c
            if best_c:
                return best_c
            return candidates[0]

        return clean

    def _probe_endpoint(
        self,
        *,
        ep: dict[str, Any],
        model_name: str,
        api_key: str,
        timeout_sec: int = 15,
        probe_chat: bool = True,
        custom_headers: Optional[dict[str, str]] = None,
    ) -> tuple[bool, Optional[float], Optional[int], Optional[bool], list[str], str, str]:
        """Run TCP, /models discovery, and optional completion probe against any custom LLM gateway."""
        tcp_ok, tcp_ms, tcp_msg = self.tcp_probe(ep["host"], ep["port"], float(timeout_sec))
        http_status: Optional[int] = None
        chat_probe_ok: Optional[bool] = None
        discovered_models: list[str] = []
        status = "ERROR"
        message = tcp_msg
        api_format = normalize_ai_format(ep.get("api_format"))

        if tcp_ok:
            model_headers = {"Content-Type": "application/json"}
            if api_format == "anthropic_messages":
                model_headers["anthropic-version"] = "2023-06-01"
                if api_key:
                    model_headers["x-api-key"] = api_key
                    model_headers["Authorization"] = f"Bearer {api_key}"
            elif api_key:
                model_headers["Authorization"] = f"Bearer {api_key}"
            if custom_headers:
                model_headers.update(custom_headers)

            try:
                with self._open_client(ep["host"], float(min(timeout_sec, 15))) as client:
                    try:
                        m_resp = client.get(ep["models_endpoint"], headers=model_headers)
                        http_status = m_resp.status_code
                        if m_resp.status_code == 200:
                            discovered_models = self._extract_discovered_models(m_resp.json())
                    except Exception as exc:
                        message = f"端口可达 ({tcp_ms}ms)，/models 检测异常: {type(exc).__name__}"

                    if probe_chat and model_name.strip():
                        eff_model = model_name.strip()
                        chat_headers, chat_body = self._build_llm_headers_and_body(
                            api_format=api_format,
                            model_name=eff_model,
                            api_key=api_key,
                            sys_prompt="",
                            user_prompt="请回复 OK",
                            temperature=0.0,
                            max_tokens=16,
                            custom_headers=custom_headers,
                        )
                        c_resp = client.post(
                            ep["chat_endpoint"],
                            headers=chat_headers,
                            json=chat_body,
                        )
                        if c_resp.status_code in (400, 404):
                            first_err = self._extract_http_error(c_resp)
                            alt_model = self._resolve_fallback_model(
                                eff_model, ep["host"], discovered_models, first_err
                            )
                            if alt_model and alt_model != eff_model:
                                retry_headers, retry_body = self._build_llm_headers_and_body(
                                    api_format=api_format,
                                    model_name=alt_model,
                                    api_key=api_key,
                                    sys_prompt="",
                                    user_prompt="请回复 OK",
                                    temperature=0.0,
                                    max_tokens=16,
                                    custom_headers=custom_headers,
                                )
                                retry_resp = client.post(
                                    ep["chat_endpoint"],
                                    headers=retry_headers,
                                    json=retry_body,
                                )
                                if retry_resp.status_code == 200:
                                    c_resp = retry_resp
                                    eff_model = alt_model
                        http_status = c_resp.status_code
                        if c_resp.status_code == 200:
                            c_body = c_resp.json()
                            extracted = self._extract_llm_text(c_body, api_format)
                            has_struct = isinstance(c_body, dict) and (
                                bool(extracted)
                                or bool(c_body.get("choices"))
                                or bool(c_body.get("content"))
                                or bool(c_body.get("output"))
                            )
                            if has_struct:
                                chat_probe_ok = True
                                status = "OK"
                                alias_note = (
                                    f"（已自动映射模型 ID: {eff_model}）"
                                    if eff_model != model_name.strip()
                                    else ""
                                )
                                message = f"端口 {ep['host']}:{ep['port']} 连通正常，模型 {eff_model} 响应成功 ({tcp_ms}ms){alias_note}"
                            else:
                                chat_probe_ok = False
                                status = "WARN"
                                message = f"接口返回 HTTP 200，但响应格式与所选协议 ({api_format}) 不匹配"
                        else:
                            chat_probe_ok = False
                            err_detail = self._extract_http_error(c_resp)
                            status = "WARN" if c_resp.status_code in (401, 403, 404, 422) else "ERROR"
                            message = f"TCP 端口 {ep['host']}:{ep['port']} 可达，但对话接口返回 HTTP {c_resp.status_code}: {err_detail}"
                    elif http_status == 200:
                        status = "OK"
                        message = (
                            f"端口 {ep['host']}:{ep['port']} 可达，发现 {len(discovered_models)} 个模型"
                            + ("（点击下方模型标签可直接填入）" if discovered_models else "")
                        )
                    elif http_status is not None:
                        status = "WARN"
                        message = f"TCP 端口可达 ({tcp_ms}ms)，/models 返回 HTTP {http_status}；请填写模型名称后进行对话实测"
            except Exception as exc:
                status = "ERROR"
                message = f"TCP 端口 {ep['host']}:{ep['port']} 可达，但 HTTP 请求失败: {type(exc).__name__}"

        return tcp_ok, tcp_ms, http_status, chat_probe_ok, discovered_models, status, message

    def test_platform_ai(
        self,
        *,
        api_format: Optional[str] = None,
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        custom_headers: Optional[str] = None,
        clear_api_key: bool = False,
        clear_custom_headers: bool = False,
    ) -> dict[str, Any]:
        """Validate saved or candidate platform custom AI endpoint and discover available models."""
        saved = self._get_platform_trial_config()
        raw_url = (base_url or saved.get("base_url") or "").strip()
        # Allow empty model when user explicitly passes model="" along with a candidate base_url (model discovery mode)
        model_name = model.strip() if (base_url or model) else str(saved.get("model") or "").strip()
        eff_fmt = normalize_ai_format(api_format or saved.get("api_format"))
        if clear_api_key:
            eff_key = ""
        elif api_key.strip():
            eff_key = api_key.strip()
        else:
            eff_key = str(saved.get("api_key") or "").strip()

        if clear_custom_headers:
            eff_headers_raw = ""
        elif custom_headers is not None and custom_headers.strip():
            eff_headers_raw = custom_headers.strip()
        else:
            eff_headers_raw = str(saved.get("custom_headers") or "").strip()
        eff_headers = parse_custom_headers(eff_headers_raw)

        if not raw_url:
            raise ValueError("请先填写 AI 接口地址（Base URL）")
        ep = parse_ai_endpoint(
            raw_url,
            allow_private=self.allow_private_endpoints,
            resolve_dns=not self.allow_private_endpoints,
            api_format=eff_fmt,
        )
        tcp_ok, tcp_ms, http_status, chat_probe_ok, discovered_models, status, message = self._probe_endpoint(
            ep=ep,
            model_name=model_name,
            api_key=eff_key,
            timeout_sec=15,
            probe_chat=bool(model_name),
            custom_headers=eff_headers,
        )
        resolved_model = model_name
        m_alias = re.search(r"已自动映射模型 ID:\s*([^）\s]+)", message)
        if m_alias:
            resolved_model = m_alias.group(1).strip()
            if saved.get("base_url") == ep["base_url"]:
                self.db.set_system_setting("public_ai_model", resolved_model)
        return {
            "ok": status == "OK",
            "status": status,
            "message": message,
            "api_format": eff_fmt,
            "chat_endpoint": ep["chat_endpoint"],
            "resolved_model": resolved_model,
            "tcp_reachable": tcp_ok,
            "tcp_latency_ms": tcp_ms,
            "http_status": http_status,
            "chat_probe_ok": chat_probe_ok,
            "discovered_models": discovered_models,
            "checked_at": now_str(),
        }

    @staticmethod
    def _extract_http_error(resp: httpx.Response) -> str:
        try:
            body = resp.json()
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict) and err.get("message"):
                    return str(err["message"])[:180]
                if body.get("detail"):
                    return str(body["detail"])[:180]
                if body.get("message"):
                    return str(body["message"])[:180]
        except Exception:
            pass
        return (resp.text or "")[:140] or "无详细错误信息"

    def ask(
        self,
        req: AIAskRequest,
        state_payload: dict[str, Any],
        stock_quote: Optional[QuoteSnapshot] = None,
        stock_bars: Optional[list[dict]] = None,
        screener_resp: Optional[LimitUpScreenResponse] = None,
        user_id: str = "default",
        stock_news: Optional[list[dict[str, str]]] = None,
        stock_flow: Optional[dict[str, Any]] = None,
    ) -> AIAskResponse:
        t0 = time.perf_counter()
        raw_cfg = self._get_raw_row(user_id=user_id)
        view = self._row_to_view(raw_cfg, user_id=user_id)
        endpoint_label = f"{view.host}:{view.port} · {view.model}"

        context_text, target_code, stock_factors, target_pos = self._assemble_context(
            req=req,
            state_payload=state_payload,
            stock_quote=stock_quote,
            stock_bars=stock_bars or [],
            screener_resp=screener_resp,
            stock_news=stock_news or [],
            stock_flow=stock_flow,
        )
        playbook = get_playbook(req.playbook_id)
        user_prompt = self._build_user_prompt(req, target_code, context_text, playbook)

        use_platform_trial = False
        trial_warnings: list[str] = []
        active_chat_endpoint = view.chat_endpoint
        active_host = view.host
        active_port = view.port
        active_model = view.model
        active_format = "openai_chat"
        active_custom_headers: dict[str, str] = {}
        active_key = str(raw_cfg.get("api_key") or "").strip()
        active_label = endpoint_label

        use_personal = view.enabled and (bool(active_key) or _is_local_host(active_host))
        if use_personal:
            try:
                ep_check = parse_ai_endpoint(
                    view.base_url,
                    allow_private=self.allow_private_endpoints,
                    resolve_dns=not self.allow_private_endpoints,
                )
                active_chat_endpoint = ep_check["chat_endpoint"]
                active_host = ep_check["host"]
                active_port = ep_check["port"]
                active_format = ep_check["api_format"]
            except ValueError as exc:
                return AIAskResponse(
                    ok=False,
                    source="llm_error",
                    model_used=view.model,
                    endpoint_label=endpoint_label,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    reply=f"**AI 配置受安全策略拦截**：{exc}",
                    drafts=[],
                    warnings=[str(exc)],
                    created_at=now_str(),
                )
        elif self._has_platform_trial():
            pub_cfg = self._get_platform_trial_config()
            trial_limit = int(pub_cfg.get("daily_limit") or 0)
            allowed, rem = self.db.consume_platform_ai_quota(user_id, trial_limit)
            if allowed:
                use_platform_trial = True
                active_format = normalize_ai_format(pub_cfg.get("api_format"))
                pub_ep = parse_ai_endpoint(
                    str(pub_cfg["base_url"]),
                    allow_private=True,
                    api_format=active_format,
                )
                active_chat_endpoint = pub_ep["chat_endpoint"]
                active_host = pub_ep["host"]
                active_port = pub_ep["port"]
                active_model = str(pub_cfg["model"])
                active_key = str(pub_cfg.get("api_key") or "")
                try:
                    active_custom_headers = parse_custom_headers(str(pub_cfg.get("custom_headers") or ""))
                except ValueError:
                    active_custom_headers = {}
                active_label = f"{pub_cfg.get('provider_name') or '平台 AI'} · {active_model}"
                if trial_limit > 0 and rem >= 0:
                    trial_warnings.append(
                        f"使用平台 AI 通道（今日剩余 {rem}/{trial_limit} 次）"
                    )
            else:
                fallback_reply, drafts, dash = self._build_local_fallback(
                    req=req,
                    target_code=target_code,
                    state_payload=state_payload,
                    stock_quote=stock_quote,
                    stock_bars=stock_bars or [],
                    screener_resp=screener_resp,
                    playbook=playbook,
                    stock_factors=stock_factors,
                    target_pos=target_pos,
                )
                return AIAskResponse(
                    ok=True,
                    source="local_rule_fallback",
                    model_used="本地量化指标摘要 (今日额度已用完)",
                    endpoint_label="今日体验额度已用完 · 本地引擎",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    reply=fallback_reply,
                    drafts=drafts,
                    dashboard=dash,
                    quant_factors=stock_factors or None,
                    news_items=stock_news or [],
                    warnings=[
                        f"今日平台免费 AI 体验额度（{trial_limit} 次/天）已用完，已降级为本地量化规则摘要。"
                    ],
                    created_at=now_str(),
                )
        else:
            fallback_reply, drafts, dash = self._build_local_fallback(
                req=req,
                target_code=target_code,
                state_payload=state_payload,
                stock_quote=stock_quote,
                stock_bars=stock_bars or [],
                screener_resp=screener_resp,
                playbook=playbook,
                stock_factors=stock_factors,
                target_pos=target_pos,
            )
            return AIAskResponse(
                ok=True,
                source="local_rule_fallback",
                model_used="本地量化指标摘要 (未配置平台 AI)",
                endpoint_label="本地量化引擎",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reply=fallback_reply,
                drafts=drafts,
                dashboard=dash,
                quant_factors=stock_factors or None,
                news_items=stock_news or [],
                warnings=[
                    "当前后台尚未配置平台 AI 接口，以上为基于本地行情与指标规则生成的量化摘要。"
                ],
                created_at=now_str(),
            )

        active_temp = float(pub_cfg.get("temperature", 0.3)) if use_platform_trial else float(view.temperature)
        active_max_tok = int(pub_cfg.get("max_tokens", 1500)) if use_platform_trial else int(view.max_tokens)
        active_timeout = int(pub_cfg.get("timeout_sec", 30)) if use_platform_trial else int(view.timeout_sec)
        sys_prompt = (
            (str(pub_cfg.get("system_prompt") or "") if use_platform_trial else view.system_prompt)
            or DEFAULT_AI_SYSTEM_PROMPT
        )
        headers, req_body = self._build_llm_headers_and_body(
            api_format=active_format,
            model_name=active_model,
            api_key=active_key,
            sys_prompt=sys_prompt,
            user_prompt=user_prompt,
            temperature=active_temp,
            max_tokens=active_max_tok,
            custom_headers=active_custom_headers,
        )

        try:
            with self._open_client(active_host, float(active_timeout)) as client:
                resp = client.post(
                    active_chat_endpoint,
                    headers=headers,
                    json=req_body,
                )
                if resp.status_code in (400, 404):
                    first_err = self._extract_http_error(resp)
                    if "model" in first_err.lower() or "模型" in first_err:
                        disc_models: list[str] = []
                        alt_model = self._resolve_fallback_model(
                            active_model, active_host, disc_models, first_err
                        )
                        if alt_model == active_model:
                            try:
                                m_ep = (
                                    pub_ep["models_endpoint"]
                                    if use_platform_trial
                                    else view.models_endpoint
                                )
                                m_resp = client.get(m_ep, headers=headers)
                                if m_resp.status_code == 200:
                                    disc_models = self._extract_discovered_models(m_resp.json())
                                    alt_model = self._resolve_fallback_model(
                                        active_model, active_host, disc_models, first_err
                                    )
                            except Exception:
                                pass
                        if alt_model and alt_model != active_model:
                            retry_headers, retry_body = self._build_llm_headers_and_body(
                                api_format=active_format,
                                model_name=alt_model,
                                api_key=active_key,
                                sys_prompt=sys_prompt,
                                user_prompt=user_prompt,
                                temperature=active_temp,
                                max_tokens=active_max_tok,
                                custom_headers=active_custom_headers,
                            )
                            retry_resp = client.post(
                                active_chat_endpoint,
                                headers=retry_headers,
                                json=retry_body,
                            )
                            if retry_resp.status_code == 200:
                                resp = retry_resp
                                active_model = alt_model
                                if use_platform_trial:
                                    active_label = f"{pub_cfg.get('provider_name') or '平台 AI'} · {active_model}"
                                    self.db.set_system_setting("public_ai_model", active_model)
        except Exception as exc:
            err_msg = (
                f"连接 AI 服务失败 ({type(exc).__name__})"
                if use_platform_trial
                else f"连接 AI 端口 {active_host}:{active_port} 失败 ({type(exc).__name__})"
            )
            return AIAskResponse(
                ok=False,
                source="llm_error",
                model_used=active_model,
                endpoint_label=active_label,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reply=(
                    f"**AI 接口调用失败**：{err_msg}\n\n请管理员在后台 **/admin → AI 接口** 检查服务配置与连通性。"
                ),
                drafts=[],
                warnings=[err_msg],
                created_at=now_str(),
            )

        if resp.status_code != 200:
            err_detail = self._extract_http_error(resp)
            err_msg = (
                f"平台 AI 服务返回 HTTP {resp.status_code}: {err_detail}"
                if use_platform_trial
                else f"AI 接口 {active_host}:{active_port} 返回 HTTP {resp.status_code}: {err_detail}"
            )
            return AIAskResponse(
                ok=False,
                source="llm_error",
                model_used=active_model,
                endpoint_label=active_label,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reply=f"**AI 接口返回异常 ({resp.status_code})**：{err_detail}",
                drafts=[],
                warnings=[err_msg],
                created_at=now_str(),
            )

        try:
            body = resp.json()
            raw_content = self._extract_llm_text(body, active_format)
        except Exception as exc:
            err_msg = f"解析 AI 响应 JSON 失败 ({type(exc).__name__})"
            return AIAskResponse(
                ok=False,
                source="llm_error",
                model_used=active_model,
                endpoint_label=active_label,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reply=f"**AI 响应格式异常**：{err_msg}",
                drafts=[],
                warnings=[err_msg],
                created_at=now_str(),
            )

        clean_reply, drafts, dashboard = _extract_structured_from_reply(
            raw_content,
            playbook=playbook,
            factors=stock_factors,
            stock_quote=stock_quote,
        )
        if dashboard is None and req.task_type == "DIAGNOSE_STOCK" and target_code:
            dashboard = _build_factor_dashboard(
                playbook=playbook,
                factors=stock_factors,
                stock_quote=stock_quote,
                pos=target_pos,
            )
        return AIAskResponse(
            ok=True,
            source="platform_trial_llm" if use_platform_trial else "llm",
            model_used=str(body.get("model") or active_model),
            endpoint_label=active_label,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            reply=clean_reply or raw_content or "模型未返回有效文本内容。",
            drafts=drafts,
            dashboard=dashboard,
            quant_factors=stock_factors or None,
            news_items=stock_news or [],
            warnings=trial_warnings,
            created_at=now_str(),
        )

    def _assemble_context(
        self,
        req: AIAskRequest,
        state_payload: dict[str, Any],
        stock_quote: Optional[QuoteSnapshot],
        stock_bars: list[dict],
        screener_resp: Optional[LimitUpScreenResponse],
        stock_news: Optional[list[dict[str, str]]] = None,
        stock_flow: Optional[dict[str, Any]] = None,
    ) -> tuple[str, str, dict[str, Any], Optional[PositionRecord]]:
        sections: list[str] = []
        watchlist = state_payload.get("watchlist") or []
        target_code = (req.stock_code or "").strip()
        if not target_code and watchlist:
            target_code = str(watchlist[0].get("stock_code") or "")

        stock_factors: dict[str, Any] = {}
        target_pos: Optional[PositionRecord] = None
        if target_code and (stock_quote is not None or stock_bars):
            watch_item = next((w for w in watchlist if w.get("stock_code") == target_code), None)
            pos_raw = next(
                (p for p in (state_payload.get("positions") or []) if p.get("stock_code") == target_code),
                None,
            )
            target_pos = PositionRecord(**pos_raw) if pos_raw else None
            ref_p = stock_quote.price if stock_quote else 0.0
            stock_factors = compute_quant_factors(target_code, stock_bars, ref_p) if stock_bars else {}
            sections.append(
                self._format_stock_context(
                    target_code, watch_item, stock_quote, stock_bars, target_pos, stock_factors, stock_news, stock_flow
                )
            )

        if screener_resp is not None:
            watch_codes = {str(w.get("stock_code")) for w in watchlist}
            sections.append(self._format_screener_context(screener_resp, watch_codes))

        if req.include_account:
            sections.append(self._format_account_context(state_payload))

        return "\n\n".join(s for s in sections if s), target_code, stock_factors, target_pos

    @staticmethod
    def _format_stock_context(
        code: str,
        watch_item: Optional[dict],
        q: Optional[QuoteSnapshot],
        bars: list[dict],
        pos: Optional[PositionRecord],
        factors: Optional[dict[str, Any]] = None,
        stock_news: Optional[list[dict[str, str]]] = None,
        stock_flow: Optional[dict[str, Any]] = None,
    ) -> str:
        lines = [f"### 当前标的上下文 ({code})"]
        if q:
            bid_vol = sum(b.volume for b in q.bids)
            ask_vol = sum(a.volume for a in q.asks)
            lines.append(
                f"- 名称/板块: {q.short_name} ({classify_board(code)}) | 现价: {q.price:.2f} ({q.change_pct:+.2f}%) | "
                f"今开: {q.open:.2f} 高: {q.high:.2f} 低: {q.low:.2f} 昨收: {q.pre_close:.2f}"
            )
            lines.append(
                f"- 量能/估值: 成交量 {q.volume / 100:.0f}手 | 成交额 {q.amount / 1e8:.2f}亿 | 换手率 {q.turnover_ratio:.2f}% | "
                f"振幅 {q.amplitude:.2f}% | PE {q.pe_ratio} | 涨停 {q.limit_up:.2f} / 跌停 {q.limit_down:.2f}"
            )
            lines.append(
                f"- 五档委托对比: 买五档总量 {bid_vol // 100}手 vs 卖五档总量 {ask_vol // 100}手"
            )
        if watch_item:
            lines.append(
                f"- 自选属性: 分组=[{watch_item.get('group_name', '默认')}] | 置顶={'是' if watch_item.get('is_pinned') else '否'} | "
                f"用户备注=\"{watch_item.get('note') or '无'}\""
            )
        if pos and pos.total_qty > 0:
            lines.append(
                f"- 当前持仓: 总持仓 {pos.total_qty}股 | T+1可用 {pos.available_qty}股 | 今买冻结 {pos.today_bought_qty}股 | "
                f"成本 {pos.avg_cost:.3f} | 浮盈 {pos.unrealized_pnl:+.2f} ({pos.unrealized_pnl_pct:+.2f}%)"
            )
        if bars:
            ordered = sorted(bars, key=lambda b: str(b["trade_date"]))
            closes = [float(b["close"]) for b in ordered]
            ma5 = compute_sma_series(closes, 5)
            ma10 = compute_sma_series(closes, 10)
            ma20 = compute_sma_series(closes, 20)
            macd = compute_macd_series(closes, 12, 26, 9)
            dif, dea, hist = macd[-1]
            lu_recent = []
            for idx in range(max(1, len(ordered) - 10), len(ordered)):
                if is_limit_up_bar(code, float(ordered[idx]["close"]), float(ordered[idx - 1]["close"]), q.short_name if q else ""):
                    lu_recent.append(str(ordered[idx]["trade_date"]))
            hi20 = max(float(b["high"]) for b in ordered[-20:])
            lo20 = min(float(b["low"]) for b in ordered[-20:])
            lines.append(
                f"- 已计算技术指标 ({ordered[-1]['trade_date']}): "
                f"MA5={ma5[-1] or '--'} | MA10={ma10[-1] or '--'} | MA20={ma20[-1] or '--'} | "
                f"MACD(DIF={dif:.3f}, DEA={dea:.3f}, HIST={hist:.3f}) | 近20日高/低: {hi20:.2f}/{lo20:.2f} | "
                f"近10日涨停日期: {', '.join(lu_recent) if lu_recent else '无'}"
            )
            if factors and factors.get("sufficient_data"):
                lines.append(
                    f"- 量化多因子快照: 趋势评分={factors.get('trend_score')}/100 ({factors.get('ma_alignment')}) | "
                    f"MA5乖离={factors.get('bias_ma5_pct')}% ({factors.get('bias_status')}) | "
                    f"量比5日={factors.get('volume_ratio_5d') or '--'} | OBV={factors.get('obv_trend')} | MFI(14)={factors.get('mfi_14') or '--'}"
                )
                lines.append(
                    f"- 通道/波动与风控参考: 布林(上={factors.get('boll_upper')}, 中={factors.get('boll_mid')}, 下={factors.get('boll_lower')}, 带宽={factors.get('boll_bandwidth_pct')}%, 收口={factors.get('boll_squeeze')}) | "
                    f"唐奇安20日={factors.get('donchian_low_20')}~{factors.get('donchian_high_20')} ({factors.get('donchian_signal')}) | "
                    f"ATR(14)={factors.get('atr_14')} ({factors.get('atr_pct')}%) | ATR止损={factors.get('atr_stop_loss_long')} | 追踪止损={factors.get('atr_trailing_stop_long')} | 2R止盈={factors.get('atr_take_profit_2r')} | "
                    f"VCP收敛比={factors.get('vcp_contraction_ratio') or '--'} | KDJ({factors.get('kdj_k')}/{factors.get('kdj_d')}/{factors.get('kdj_j')} {factors.get('kdj_status')}) | ADX(14)={factors.get('adx_14') or '--'} ({factors.get('adx_regime')})"
                )
            tail_bars = ", ".join(
                f"{b['trade_date']}(收{float(b['close']):.2f}/{float(b.get('change_pct', 0.0)):+.2f}%)"
                for b in ordered[-5:]
            )
            lines.append(f"- 近5日日线摘要: {tail_bars}")
        if stock_flow:
            flow_line = CapitalFlowService.format_flow_context(stock_flow)
            if flow_line:
                lines.append(flow_line)
        if stock_news:
            news_block = NewsIntelService.format_news_context(stock_news)
            if news_block:
                lines.append(news_block)
        return "\n".join(lines)

    @staticmethod
    def _format_screener_context(resp: LimitUpScreenResponse, watch_codes: set[str]) -> str:
        board_cnt = Counter(it.board for it in resp.items)
        ind_cnt = Counter(it.industry or "其他" for it in resp.items)
        top_industries = ", ".join(f"{k}({v}只)" for k, v in ind_cnt.most_common(8))
        leaders = [
            f"{it.short_name}({it.stock_code}, {it.board}, {it.industry or '--'}, {it.limit_up_count}板/{it.max_consecutive_boards}连板, 换手{it.turnover_ratio:.1f}%, 额{it.amount / 1e8:.2f}亿, 今日{it.latest_change_pct:+.2f}%)"
            for it in resp.items[:15]
        ]
        in_watch = [f"{it.short_name}({it.stock_code}, {it.limit_up_count}板)" for it in resp.items if it.stock_code in watch_codes]
        return "\n".join(
            [
                f"### 近 {resp.days} 日全市场涨停池 ({resp.trade_dates[0] if resp.trade_dates else '--'} ~ {resp.trade_dates[-1] if resp.trade_dates else '--'})",
                f"- 数据源: {resp.source} | 总命中: {resp.total_hits} 只 | 板块分布: {dict(board_cnt)}",
                f"- 高频行业题材 Top8: {top_industries or '暂无分类'}",
                f"- 与当前自选股重叠: {', '.join(in_watch) if in_watch else '无'}",
                "- 连板/活跃前 15 标的: " + ("；".join(leaders) if leaders else "无"),
            ]
        )

    @staticmethod
    def _calc_pos_ratio_pct(acc: dict[str, Any]) -> float:
        total_assets = float(acc.get("total_assets") or 0.0)
        market_value = float(acc.get("market_value") or 0.0)
        if total_assets <= 0:
            return 0.0
        return (market_value / total_assets) * 100.0

    @classmethod
    def _format_account_context(cls, state_payload: dict[str, Any]) -> str:
        acc = state_payload.get("account") or {}
        risk = state_payload.get("risk_config") or {}
        positions = state_payload.get("positions") or []
        orders = (state_payload.get("orders") or [])[:8]
        trades = (state_payload.get("trades") or [])[:8]
        strats = state_payload.get("strategies") or []
        rejected = [o for o in orders if o.get("status") == "REJECTED"]
        pos_ratio = cls._calc_pos_ratio_pct(acc)
        pos_details = "；".join(
            f"{p.get('short_name')}({p.get('stock_code')}, {p.get('total_qty')}股/可用{p.get('available_qty')}, 浮盈{float(p.get('unrealized_pnl_pct', 0)):+.2f}%)"
            for p in positions[:6]
        )
        return "\n".join(
            [
                "### 模拟账户与风控上下文",
                f"- 交易日: {acc.get('current_trade_date')} | 行情模式: {acc.get('market_mode')} | "
                f"总资产: {float(acc.get('total_assets', 0)):,.2f} | 可用资金: {float(acc.get('available_cash', 0)):,.2f} | "
                f"持仓市值: {float(acc.get('market_value', 0)):,.2f} ({pos_ratio:.1f}%) | 累计盈亏: {float(acc.get('total_pnl', 0)):+,.2f} ({float(acc.get('total_pnl_pct', 0)):+.2f}%)",
                f"- 风控规则: 单票上限 {risk.get('max_single_position_pct', 100)}% | 单笔限额 {risk.get('max_order_amount', 0)} | "
                f"总亏损熔断 {risk.get('max_total_loss_pct', 0)}% | 启用自动策略数: {sum(1 for s in strats if s.get('enabled'))}",
                f"- 持仓数: {len(positions)} 只（{pos_details or '空仓'}） | 近期成交: {len(trades)} 笔 | 近期风控拒单: {len(rejected)} 笔",
            ]
        )

    @staticmethod
    def _build_user_prompt(
        req: AIAskRequest,
        target_code: str,
        context_text: str,
        playbook: Optional[dict[str, Any]] = None,
    ) -> str:
        pb = playbook or get_playbook(req.playbook_id)
        pb_block = ""
        if req.task_type in ("DIAGNOSE_STOCK", "CHAT") and pb:
            pb_block = f"\n\n### 选用分析战法：{pb['name']}\n{pb['instructions']}"
        task_goals = {
            "DIAGNOSE_STOCK": (
                f"请严格依据【{pb['name']}】战法视角对标的 {target_code} 进行多因子盘面诊断，"
                "给出空仓/持仓操作建议、风险警报与看点，并在末尾 ```json``` 块中附带完整 \"dashboard\"（含 4 个狙击点位 sniper_points）及建议参数 \"drafts\"。"
            ),
            "SCREENER_SUMMARY": f"请梳理近 {req.screener_days} 日涨停股池的主线题材方向、连板梯队高度、大资金容量标的特征，并指出需规避的高位风险。",
            "DAILY_REVIEW": "请结合当前账户仓位、持仓盈亏、成交记录与风控配置，输出今日账户诊断与下一步仓位/风控改进建议。",
            "PARSE_BACKTEST_OR_RULE": "请将用户需求准确转译为客观分析与末尾 JSON drafts（BACKTEST / STRATEGY / ALERT / ORDER_PREFILL）。",
            "CHAT": "请基于以上实时行情、多因子数据与模拟账户上下文回答用户问题。",
        }
        goal = task_goals.get(req.task_type, task_goals["CHAT"])
        extra = f"\n\n用户补充指令：{req.prompt.strip()}" if req.prompt.strip() else ""
        return f"{context_text}{pb_block}\n\n### 任务目标\n{goal}{extra}"

    @classmethod
    def _build_local_fallback(
        cls,
        req: AIAskRequest,
        target_code: str,
        state_payload: dict[str, Any],
        stock_quote: Optional[QuoteSnapshot],
        stock_bars: list[dict],
        screener_resp: Optional[LimitUpScreenResponse],
        playbook: Optional[dict[str, Any]] = None,
        stock_factors: Optional[dict[str, Any]] = None,
        target_pos: Optional[PositionRecord] = None,
    ) -> tuple[str, list[AIActionDraft], Optional[AIDecisionDashboard]]:
        drafts: list[AIActionDraft] = []
        pb = playbook or get_playbook(req.playbook_id)
        if req.task_type == "SCREENER_SUMMARY" and screener_resp is not None:
            ind_cnt = Counter(it.industry or "未分类" for it in screener_resp.items)
            board_cnt = Counter(it.board for it in screener_resp.items)
            top_ind = "、".join(f"**{k}**({v}只)" for k, v in ind_cnt.most_common(5))
            top3 = "；".join(
                f"{it.short_name}({it.stock_code}, {it.limit_up_count}板/{it.max_consecutive_boards}连板)"
                for it in screener_resp.items[:5]
            )
            reply = (
                f"### 近 {screener_resp.days} 日涨停池本地结构化归纳\n"
                f"- **总体规模**：共命中 **{screener_resp.total_hits}** 只涨停股（主板 {board_cnt.get('主板', 0)} / 创业板 {board_cnt.get('创业板', 0)} / 科创板 {board_cnt.get('科创板', 0)}）。\n"
                f"- **集中题材行业**：{top_ind or '暂无'}。\n"
                f"- **高标活跃前排**：{top3 or '暂无'}。\n"
                f"- **风险提示**：关注高换手多连板次日分歧承接情况，优先结合分时量价与止损风控。"
            )
            return reply, drafts, None

        if req.task_type == "DAILY_REVIEW":
            acc = state_payload.get("account") or {}
            pos = state_payload.get("positions") or []
            pos_ratio = cls._calc_pos_ratio_pct(acc)
            pos_desc = "、".join(f"{p.get('short_name')}({p.get('total_qty')}股)" for p in pos[:4])
            reply = (
                f"### 账户本地体检摘要 ({acc.get('current_trade_date', '--')})\n"
                f"- **总资产 / 收益率**：¥{float(acc.get('total_assets', 0)):,.2f}（{float(acc.get('total_pnl_pct', 0)):+.2f}%），总仓位 **{pos_ratio:.1f}%**。\n"
                f"- **当前持仓**：{len(pos)} 只标的中{f'（{pos_desc}）' if pos_desc else ''}，需注意当日新买入筹码受 T+1 限制次日方可卖出。\n"
                f"- **风控建议**：建议为高频波动标的配置单票仓位上限及自动化止损/预警规则。"
            )
            return reply, drafts, None

        if target_code and stock_quote:
            f = stock_factors or (
                compute_quant_factors(target_code, stock_bars, stock_quote.price) if stock_bars else {}
            )
            dash = _build_factor_dashboard(
                playbook=pb,
                factors=f,
                stock_quote=stock_quote,
                pos=target_pos,
            )
            lines = [
                f"### {stock_quote.short_name} ({target_code}) 本地多因子决策分析 · {pb['name']}",
                f"- **最新盘面**：现价 **{stock_quote.price:.2f}** ({stock_quote.change_pct:+.2f}%)，换手率 **{stock_quote.turnover_ratio:.2f}%**，涨停 {stock_quote.limit_up:.2f} / 跌停 {stock_quote.limit_down:.2f}。",
            ]
            if f and f.get("sufficient_data"):
                lines.append(
                    f"- **均线与动量**：趋势评分 **{f.get('trend_score')}/100**（{f.get('ma_alignment')}），"
                    f"MA5={f.get('ma5') or '--'} / MA20={f.get('ma20') or '--'}，MA5乖离 {f.get('bias_ma5_pct')}% ({f.get('bias_status')})。"
                )
                lines.append(
                    f"- **通道与资金因子**：KDJ {f.get('kdj_status')} (J={f.get('kdj_j')})，OBV {f.get('obv_trend')}，"
                    f"MFI(14)={f.get('mfi_14') or '--'}，ATR(14)={f.get('atr_14')}（风控止损 {f.get('atr_stop_loss_long')}）。"
                )
            elif stock_bars and len(stock_bars) >= 5:
                ordered = sorted(stock_bars, key=lambda b: str(b["trade_date"]))
                closes = [float(b["close"]) for b in ordered]
                ma5 = compute_sma_series(closes, 5)[-1]
                lines.append(f"- **均线参考**：MA5={ma5 or '--'}（历史日线条数较少，部分长周期因子待补齐）。")

            drafts.append(
                AIActionDraft(
                    kind="BACKTEST",
                    title=f"为 {stock_quote.short_name} 运行 MA5/MA20 回测",
                    summary="90日日线回测 · 仓位95% · 止损8%",
                    payload=BacktestRequest(
                        stock_code=target_code,
                        strategy_type="MA_CROSS",
                        days=90,
                        fast_period=5,
                        slow_period=20,
                        position_pct=95,
                        stop_loss_pct=8.0,
                    ).model_dump(),
                )
            )
            return "\n".join(lines), drafts, dash

        return "当前本地无足够标的数据可供分析，请先选择自选股或配置外部 AI 端口。", drafts, None
