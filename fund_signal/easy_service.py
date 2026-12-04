# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""简易入口固定流程：取数、开发段自动选型、留出评价、当期策略。"""

import json
import re

import pandas as pd

from .market_context import market_context
from .online_data import _get_text, fetch_market_history, fetch_prepared_nav
from .research import run_research
from .strategy import get_policy, policy_state, simulate_policy


def fund_profile(code):
    text = _get_text("https://fund.eastmoney.com/js/fundcode_search.js")
    match = re.search(r"var\s+r\s*=\s*(\[.*\])\s*;", text, re.S)
    if not match:
        raise ValueError("基金类型列表格式变更。")
    rows = json.loads(match[1])
    row = next((r for r in rows if str(r[0]) == code), None)
    if row is None or len(row) < 4:
        raise ValueError("未找到基金名称及类型。")
    kind = str(row[3])
    equity = ("股票" in kind or "偏股" in kind) and not any(
        word in kind for word in ("QDII", "海外", "全球", "美元", "港股")
    )
    return {"name": str(row[2]), "type": kind, "equity": equity}


def analyze_code(code, horizon):
    if not isinstance(code, str) or not re.fullmatch(r"\d{6}", code):
        raise ValueError("请输入6位数字基金代码。")
    get_policy(horizon)
    prepared = fetch_prepared_nav(code)
    histories, warnings = fetch_market_history()
    try:
        profile = fund_profile(code)
    except Exception as err:
        profile = {"name": code, "type": "未核验", "equity": False}
        warnings.append(f"基金名称/类型核验失败：{err}")
    benchmark = histories.get("沪深300") if profile["equity"] else None
    if not profile["equity"]:
        warnings.append(
            "未确认属于A股股票/偏股基金：不将A股指数硬套进模型；"
            "仅展示净值研究与市场背景，不生成主动加仓金额。"
        )
    result = run_research(
        prepared.nav,
        benchmark,
        horizon=horizon,
        cost_bps=15,
        feature_profile="period",
        selection_objective="accuracy",
    )
    ledger = simulate_policy(
        result.predictions.selected,
        prepared.nav,
        policy_state(prepared.nav, horizon),
        horizon,
        cost_bps=15,
        model_enabled=result.selected.model_type != "prior",
    )
    return {
        "code": code,
        "horizon": horizon,
        "prepared": prepared,
        "benchmark": benchmark,
        "histories": histories,
        "context": market_context(histories, asof=prepared.nav.date.max()),
        "profile": profile,
        "warnings": warnings,
        "research": result,
        "ledger": ledger,
        "captured": str(pd.Timestamp.now()),
        "objective": "accuracy",
    }
