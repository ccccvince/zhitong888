from __future__ import annotations

from typing import Any


STRATEGY_PLAYBOOKS: list[dict[str, Any]] = [
    {
        "id": "all_round",
        "name": "综合决策仪表盘",
        "category": "framework",
        "short_desc": "趋势结构 + 乖离控制 + ATR风控 + 量价资金全维诊断",
        "instructions": (
            "综合评估均线排列、MA5乖离率(严进控制<5%)、MACD动量、OBV/MFI量价配合、"
            "布林带与唐奇安突破位置及ATR风险收益比，输出明确的多空评分与狙击价位。"
        ),
    },
    {
        "id": "vcp_breakout",
        "name": "VCP 波动收敛突破",
        "category": "quant",
        "short_desc": "Minervini 振幅收敛 + 缩量蓄势 + 枢轴放量突破",
        "instructions": (
            "重点核查 Stage-2 趋势(MA20/MA60向上、dist_from_high_60_pct >= -12%)、"
            "vcp_contraction_ratio < 0.70 或 boll_squeeze，以及突破当日 volume_ratio_5d >= 1.5 与 OBV 上升。"
            "若满足则在枢轴上沿右侧跟进，初始止损锚定 atr_stop_loss_long 或收敛区下沿。"
        ),
    },
    {
        "id": "shrink_pullback",
        "name": "缩量回踩支撑",
        "category": "pattern",
        "short_desc": "多头趋势中缩量回踩 MA5/MA10/MA20 均线低吸",
        "instructions": (
            "核查是否处于多头结构(MA5>MA20 或 MA10>MA20)下的良性回踩：bias_ma5_pct 处于 -2%~3% 区间、"
            "volume_ratio_5d <= 0.85 呈明显缩量抛压衰竭，且未放量跌破 MA20。优先在 MA10/MA20 附近布局。"
        ),
    },
    {
        "id": "bull_trend",
        "name": "均线多头趋势",
        "category": "trend",
        "short_desc": "MA5>MA10>MA20 顺势持仓，MACD与ADX趋势强度确认",
        "instructions": (
            "重点考察 MA5>MA10>MA20 多头排列持续性、ADX(14)>=25 且 +DI>-DI 的强趋势状态，"
            "以及 20 日 VWAP 上方稳步推升节奏，持仓关注 atr_trailing_stop_long 动态移动止盈。"
        ),
    },
    {
        "id": "box_oscillation",
        "name": "箱体震荡低吸",
        "category": "reversal",
        "short_desc": "ADX<18 震荡市下沿低吸、上沿高抛波段思路",
        "instructions": (
            "识别唐奇安 20 日高低箱体边界及布林上下轨(boll_pct_b)。当 ADX<18 或均线走平时禁止追高，"
            "靠近 boll_lower / donchian_low_10 且 KDJ 低位拐头时低吸，靠近箱体上沿减仓兑现。"
        ),
    },
    {
        "id": "volume_breakout",
        "name": "放量平台突破",
        "category": "pattern",
        "short_desc": "放量突破 20 日前高/布林收口，配合 MFI 资金流入",
        "instructions": (
            "关注 donchian_signal 是否触发 breakout_20_high 或 boll_squeeze_breakout，"
            "验证 volume_ratio_5d >= 1.5 及 MFI(14) > 55 真金白银净流入，警惕无量假突破与高乖离回落。"
        ),
    },
    {
        "id": "weak_to_strong",
        "name": "弱转强情绪与波段转折",
        "category": "hot",
        "short_desc": "分歧反包转强 / 趋势缩量回调止跌转强 / 板块轮动补涨转强",
        "instructions": (
            "按三大经典弱转强模型逐项核查：①连板/涨停后分歧转强（前日炸板回落或晋级失败后次日平/高开快速修复反包或创新高）；"
            "②趋势回调止跌转强（上升趋势中缩量回调或跌破MA5/MA10诱空后，放量中大阳线收复失地）；"
            "③板块轮动补涨转强（主线核心股走高后，前期掉队/折价同题材标的突然放量拉升、缩小折价）。"
            "结合 weak_to_strong 评分、5日量比、MA5乖离率与主力资金流向，给出明确介入条件与硬止损位。"
        ),
    },
    {
        "id": "dragon_head",
        "name": "龙头情绪博弈",
        "category": "hot",
        "short_desc": "涨停基因/高换手承接/主线题材辨识度与分歧买点",
        "instructions": (
            "结合近期涨停日期、高换手流动性、盘口五档委比及日内振幅，区分板块核心领涨龙头与跟风杂毛。"
            "重点防范连板高标乖离率过大(>8%)的次日核按钮风险，严格设置硬止损。"
        ),
    },
    {
        "id": "rsi_reversal",
        "name": "超跌企稳反弹",
        "category": "reversal",
        "short_desc": "KDJ(J<15)/RSI/MFI 超卖共振 + 缩量止跌试错",
        "instructions": (
            "观察 bias_ma5_pct 负乖离扩大、KDJ 超卖或低位金叉、RSI(14)/MFI(14) 低位钝化企稳。"
            "强调左侧试错仅限轻仓分批，若跌破近10日低点/ATR止损位必须果断纠错止损。"
        ),
    },
]

_PLAYBOOK_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in STRATEGY_PLAYBOOKS}


def list_playbooks() -> list[dict[str, Any]]:
    return [dict(p) for p in STRATEGY_PLAYBOOKS]


def get_playbook(playbook_id: str | None) -> dict[str, Any]:
    pid = (playbook_id or "").strip()
    return dict(_PLAYBOOK_BY_ID.get(pid) or STRATEGY_PLAYBOOKS[0])
