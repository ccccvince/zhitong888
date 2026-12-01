from __future__ import annotations

import html
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

import httpx

from app.engine.market_feed import MarketDataManager
from app.engine.quant_factors import compute_default_sniper_points, compute_quant_factors
from app.models import AIAskRequest, MarketMode
from app.security import beijing_now, validate_outbound_http_url
from app.storage import Database, now_str, today_str

DigestWebhookClientFactory = Callable[[float], httpx.Client]


def _default_webhook_client(timeout_sec: float) -> httpx.Client:
    return httpx.Client(timeout=timeout_sec)


class DailyDigestService:
    """Builds and dispatches daily closing decision digests via email and WeCom/Feishu/DingTalk/custom webhooks."""

    def __init__(
        self,
        db: Database,
        feed: MarketDataManager,
        clock: Any,
        ai_assistant: Any = None,
        email_service: Any = None,
        allow_private_webhooks: bool = False,
        http_client_factory: DigestWebhookClientFactory = _default_webhook_client,
    ) -> None:
        self.db = db
        self.feed = feed
        self.clock = clock
        self.ai_assistant = ai_assistant
        self.email_service = email_service
        self.allow_private_webhooks = allow_private_webhooks
        self.http_client_factory = http_client_factory

    def get_config_view(self, user_id: str) -> dict[str, Any]:
        cfg = self.db.get_digest_config(user_id)
        user = self.db.get_user_by_id(user_id) if user_id != "default" else None
        email_addr = str(user.get("email") or "") if user else ""
        email_verified = bool(user.get("email_verified", 0)) if user else False
        email_ready = bool(self.email_service and self.email_service.is_configured() and email_addr and email_verified)
        return {
            **cfg,
            "user_email": email_addr,
            "user_email_verified": email_verified,
            "email_channel_ready": email_ready,
        }

    def save_config(
        self,
        user_id: str,
        *,
        enabled: bool,
        send_time: str,
        notify_email: bool,
        webhook_url: str,
        include_ai: bool,
    ) -> dict[str, Any]:
        clean_time = (send_time or "15:35").strip()
        if len(clean_time) != 5 or clean_time[2] != ":" or not (clean_time[:2].isdigit() and clean_time[3:].isdigit()):
            raise ValueError("推送时间格式需为 HH:MM（例如 15:35）")
        hh, mm = int(clean_time[:2]), int(clean_time[3:])
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError("推送时间超出 00:00 ~ 23:59 范围")

        clean_wh = (webhook_url or "").strip()
        if clean_wh:
            clean_wh = validate_outbound_http_url(
                clean_wh,
                allow_private=self.allow_private_webhooks,
                resolve_dns=True,
                label="日报 Webhook 地址",
            )

        self.db.save_digest_config(
            user_id=user_id,
            enabled=enabled,
            send_time=f"{hh:02d}:{mm:02d}",
            notify_email=notify_email,
            webhook_url=clean_wh,
            include_ai=include_ai,
        )
        return self.get_config_view(user_id)

    def build_digest_for_user(self, user_id: str, use_ai: bool = True) -> dict[str, Any]:
        with self.db.connect() as conn:
            acc_row = conn.execute("SELECT * FROM account WHERE user_id = ?", (user_id,)).fetchone()
            watch_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT stock_code, short_name, is_pinned, group_name, note FROM watchlist "
                    "WHERE user_id = ? ORDER BY is_pinned DESC, added_at ASC LIMIT 8",
                    (user_id,),
                ).fetchall()
            ]
            positions = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM positions WHERE user_id = ? AND total_qty > 0",
                    (user_id,),
                ).fetchall()
            ]
            risk_row = conn.execute("SELECT * FROM risk_config WHERE user_id = ?", (user_id,)).fetchone()

        acc = dict(acc_row) if acc_row else {
            "user_id": user_id,
            "initial_cash": 1_000_000.0,
            "available_cash": 1_000_000.0,
            "frozen_cash": 0.0,
            "current_trade_date": today_str(),
            "market_mode": MarketMode.REAL.value,
        }
        risk_cfg = dict(risk_row) if risk_row else {"max_single_position_pct": 100.0, "max_order_amount": 0.0, "max_total_loss_pct": 0.0}
        mode = MarketMode(acc.get("market_mode") or MarketMode.REAL.value)
        items_pairs = [(str(w["stock_code"]), str(w["short_name"])) for w in watch_rows]
        quotes_map = self.feed.get_cached_quotes(mode)
        missing = [it for it in items_pairs if it[0] not in quotes_map]
        if missing:
            fetched = self.feed.refresh_quotes(missing, mode=mode)
            quotes_map = {**quotes_map, **fetched}
        indices = self.feed.get_cached_indices(mode) or self.feed.fetch_indices(mode)

        rows: list[dict[str, Any]] = []
        buy_cnt = watch_cnt = sell_cnt = 0
        for code, sname in items_pairs:
            q = quotes_map.get(code)
            bars = self.feed.fetch_daily_kline(code, 90)
            ref_p = q.price if q else (float(bars[-1]["close"]) if bars else 0.0)
            factors = compute_quant_factors(code, bars, ref_p) if bars else {}
            sniper = compute_default_sniper_points(factors, ref_p)
            score = int(factors.get("trend_score") or 50)
            bias = factors.get("bias_ma5_pct")
            if score >= 68 and (bias is None or float(bias) <= 5.5):
                sig, sig_lbl = "BUY", "买入"
                buy_cnt += 1
            elif score <= 38 or (bias is not None and float(bias) > 9.0):
                sig, sig_lbl = "SELL", "卖出" if score <= 35 else "观望"
                if sig == "SELL":
                    sell_cnt += 1
                else:
                    watch_cnt += 1
            else:
                sig, sig_lbl = "WATCH", "观望"
                watch_cnt += 1
            rows.append(
                {
                    "stock_code": code,
                    "short_name": q.short_name if q else sname,
                    "price": round(ref_p, 2),
                    "change_pct": round(q.change_pct, 2) if q else 0.0,
                    "signal": sig,
                    "signal_label": sig_lbl,
                    "trend_score": score,
                    "ma_alignment": factors.get("ma_alignment") or "--",
                    "ideal_buy": sniper.get("ideal_buy"),
                    "stop_loss": sniper.get("stop_loss"),
                    "take_profit": sniper.get("take_profit"),
                }
            )

        mkt_val = sum((quotes_map.get(p["stock_code"]).price if quotes_map.get(p["stock_code"]) else float(p["avg_cost"])) * int(p["total_qty"]) for p in positions)
        tot_assets = float(acc.get("available_cash") or 0) + float(acc.get("frozen_cash") or 0) + mkt_val
        init_cash = float(acc.get("initial_cash") or 1_000_000.0)
        tot_pnl_pct = ((tot_assets - init_cash) / init_cash) * 100.0 if init_cash > 0 else 0.0

        ai_summary = ""
        if use_ai and self.ai_assistant is not None:
            try:
                state_snap = {
                    "account": {
                        **acc,
                        "total_assets": round(tot_assets, 2),
                        "market_value": round(mkt_val, 2),
                        "total_pnl": round(tot_assets - init_cash, 2),
                        "total_pnl_pct": round(tot_pnl_pct, 2),
                    },
                    "positions": positions,
                    "watchlist": watch_rows,
                    "orders": [],
                    "trades": [],
                    "strategies": [],
                    "risk_config": risk_cfg,
                }
                ai_res = self.ai_assistant.ask(
                    AIAskRequest(task_type="DAILY_REVIEW", include_account=True),
                    state_snap,
                    user_id=user_id,
                )
                ai_summary = (ai_res.reply or "").strip()[:1200]
            except Exception:
                ai_summary = ""

        d_str = today_str()
        title = f"智瞳量化 · {d_str} 收盘决策简报"
        idx_lines = [
            f"- {idx.name}: {idx.price:.2f} ({idx.change_pct:+.2f}%)"
            for idx in indices[:4]
        ]
        stock_lines = [
            f"- **{r['short_name']}({r['stock_code']})** ¥{r['price']:.2f} ({r['change_pct']:+.2f}%) | "
            f"**{r['signal_label']}** · 评分 {r['trend_score']} | 买点 {r['ideal_buy'] or '--'} / 止损 {r['stop_loss'] or '--'} / 止盈 {r['take_profit'] or '--'}"
            for r in rows
        ]
        md_parts = [
            f"# {title}",
            f"> 分析自选 **{len(rows)}** 只 | 买入:{buy_cnt} 观望:{watch_cnt} 卖出:{sell_cnt} | 账户总资产 ¥{tot_assets:,.2f} ({tot_pnl_pct:+.2f}%)",
            "",
            "## 大盘指数快照",
            *(idx_lines or ["- 暂无指数快照"]),
            "",
            "## 自选决策清单",
            *(stock_lines or ["- 暂无自选股"]),
        ]
        if ai_summary:
            md_parts.extend(["", "## AI 账户复盘摘要", ai_summary])
        md_parts.extend(["", f"---", f"生成时间: {now_str()}"])
        markdown_text = "\n".join(md_parts)

        rows_html = "".join(
            f"<tr>"
            f"<td style='padding:6px 8px;border-bottom:1px solid #e2e8f0;'>{html.escape(r['short_name'])} ({html.escape(r['stock_code'])})</td>"
            f"<td style='padding:6px 8px;border-bottom:1px solid #e2e8f0;'>¥{r['price']:.2f} ({r['change_pct']:+.2f}%)</td>"
            f"<td style='padding:6px 8px;border-bottom:1px solid #e2e8f0;font-weight:700;'>{html.escape(r['signal_label'])} ({r['trend_score']})</td>"
            f"<td style='padding:6px 8px;border-bottom:1px solid #e2e8f0;'>买 {r['ideal_buy'] or '--'} / 损 {r['stop_loss'] or '--'} / 盈 {r['take_profit'] or '--'}</td>"
            f"</tr>"
            for r in rows
        )
        email_html = f"""
        <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:680px;margin:0 auto;padding:20px;border:1px solid #e2e8f0;border-radius:10px;background:#ffffff;color:#0f172a;">
          <h2 style="margin:0 0 8px;color:#1d4ed8;">{html.escape(title)}</h2>
          <p style="margin:0 0 14px;color:#475569;font-size:13px;">分析 {len(rows)} 只自选股 · 买入 {buy_cnt} / 观望 {watch_cnt} / 卖出 {sell_cnt} · 账户总资产 ¥{tot_assets:,.2f} ({tot_pnl_pct:+.2f}%)</p>
          <table style="width:100%;border-collapse:collapse;font-size:12.5px;text-align:left;margin-bottom:14px;">
            <thead><tr style="background:#f8fafc;color:#475569;">
              <th style="padding:6px 8px;">标的</th><th style="padding:6px 8px;">收盘/涨跌</th><th style="padding:6px 8px;">信号/评分</th><th style="padding:6px 8px;">狙击参考价</th>
            </tr></thead>
            <tbody>{rows_html}</tbody>
          </table>
          {f'<div style="padding:10px 12px;background:#f8fafc;border-left:3px solid #2563eb;font-size:13px;white-space:pre-wrap;">{html.escape(ai_summary)}</div>' if ai_summary else ''}
          <p style="margin:14px 0 0;font-size:11.5px;color:#94a3b8;">智瞳量化自动生成 · 仅供参考，不构成投资建议。</p>
        </div>
        """

        return {
            "trade_date": d_str,
            "title": title,
            "counts": {"total": len(rows), "buy": buy_cnt, "watch": watch_cnt, "sell": sell_cnt},
            "indices": [{"name": idx.name, "price": idx.price, "change_pct": idx.change_pct} for idx in indices[:4]],
            "items": rows,
            "ai_summary": ai_summary,
            "markdown": markdown_text,
            "html": email_html,
            "generated_at": now_str(),
        }

    def send_webhook_digest(self, webhook_url: str, title: str, markdown_text: str) -> tuple[bool, str]:
        try:
            url = validate_outbound_http_url(
                webhook_url,
                allow_private=self.allow_private_webhooks,
                resolve_dns=True,
                label="日报 Webhook 地址",
            )
            host = (urlsplit(url).hostname or "").lower()
            if "qyapi.weixin.qq.com" in host:
                payload: dict[str, Any] = {"msgtype": "markdown", "markdown": {"content": markdown_text[:3800]}}
            elif "feishu" in host or "larksuite" in host:
                payload = {"msg_type": "text", "content": {"text": f"{title}\n\n{markdown_text[:3500]}"}}
            elif "dingtalk" in host:
                payload = {"msgtype": "markdown", "markdown": {"title": title, "text": markdown_text[:3800]}}
            else:
                payload = {"title": title, "markdown": markdown_text, "source": "智瞳量化"}

            with self.http_client_factory(8.0) as client:
                resp = client.post(url, json=payload)
            if 200 <= resp.status_code < 300:
                return True, f"Webhook 推送成功 (HTTP {resp.status_code})"
            return False, f"Webhook 返回 HTTP {resp.status_code}"
        except Exception as exc:
            return False, f"Webhook 推送失败: {exc}"

    def dispatch_digest_for_user(self, user_id: str, force: bool = False) -> dict[str, Any]:
        cfg = self.db.get_digest_config(user_id)
        digest = self.build_digest_for_user(user_id, use_ai=bool(cfg.get("include_ai", True)))
        channels: list[str] = []
        any_ok = False

        if cfg.get("notify_email", True) and self.email_service and self.email_service.is_configured():
            user = self.db.get_user_by_id(user_id) if user_id != "default" else None
            if user and user.get("email") and bool(user.get("email_verified", 0)):
                ok_mail, msg_mail = self.email_service.send_email(
                    to_email=str(user["email"]),
                    subject=digest["title"],
                    html_body=digest["html"],
                    text_body=digest["markdown"],
                )
                channels.append(f"邮件: {'成功' if ok_mail else msg_mail}")
                if ok_mail:
                    any_ok = True
            elif force:
                channels.append("邮件: 未配置或未验证收件邮箱")

        wh_url = str(cfg.get("webhook_url") or "").strip()
        if wh_url:
            ok_wh, msg_wh = self.send_webhook_digest(wh_url, digest["title"], digest["markdown"])
            channels.append(msg_wh)
            if ok_wh:
                any_ok = True

        if not channels:
            channels.append("仅生成简报预览（未启用邮件或 Webhook 渠道）")

        status = "OK" if any_ok else "PREVIEW_ONLY"
        summary_msg = "；".join(channels)
        self.db.mark_digest_sent(user_id, digest["trade_date"], status, summary_msg)
        return {
            "ok": any_ok or force,
            "status": status,
            "message": summary_msg,
            "digest": digest,
        }

    def maybe_run_scheduled_digests(self) -> list[dict[str, Any]]:
        session = self.clock.session_status()
        if not session.get("is_trading_day"):
            return []
        now_bj = beijing_now()
        hhmm = now_bj.strftime("%H:%M")
        d_str = now_bj.strftime("%Y-%m-%d")
        results: list[dict[str, Any]] = []
        for cfg in self.db.list_enabled_digest_configs():
            uid = str(cfg["user_id"])
            if str(cfg.get("last_sent_date") or "") == d_str:
                continue
            if hhmm < str(cfg.get("send_time") or "15:35"):
                continue
            if not (cfg.get("notify_email") or cfg.get("webhook_url")):
                continue
            results.append(self.dispatch_digest_for_user(uid, force=False))
        return results
