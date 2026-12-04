# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fund_signal.portfolio import build_portfolio, parse_positions, parse_watchlist


def report(code="000001", *, amount=500, fresh=True, equity=True):
    dates = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=150)
    if not fresh:
        dates = dates - pd.Timedelta(days=30)
    nav = pd.DataFrame({"date": dates, "nav": np.linspace(1, 2, 150)})
    return {
        "code": code,
        "horizon": 20,
        "captured": str(pd.Timestamp.now()),
        "profile": {"name": code, "type": "股票型", "equity": equity},
        "prepared": SimpleNamespace(nav=nav, adjusted=True, notes=[]),
        "research": SimpleNamespace(
            latest_prob=0.8,
            horizon=20,
            latest_date=dates[-1],
            evidence=True,
            scores=pd.DataFrame({"accuracy": [0.65, 0.5]}, index=["selected", "baseline"]),
        ),
        "ledger": SimpleNamespace(
            strategy_metrics={"total_return": 0.3, "max_drawdown": -0.1, "n_trades": 20},
            benchmark_metrics={"total_return": 0.1, "max_drawdown": -0.2},
        ),
        "context": {"status": "supportive", "label": "环境支持", "asof": dates[-1]},
        "warnings": [],
        "_test_amount": amount,
    }


def fake_plan(**kw):
    amount = (min(kw["limit"], 0.3) - kw["current_weight"]) * kw["capital"]
    if not kw["evidence"] or not kw["adjusted"] or not kw["net_edge"]:
        amount = None
    if (pd.Timestamp.now().normalize() - kw["latest_date"]).days > 7:
        amount = None
    if kw["current_weight"] > kw["limit"]:
        amount = -min(kw["current_weight"] - kw["limit"], kw["max_step"]) * kw["capital"]
    return {
        "position": {"amount": amount},
        "headline": "测试条件",
        "why": ["测试依据"],
        "market": "趋势检查",
        "market_context": "市场检查",
    }


@pytest.fixture(autouse=True)
def plans(monkeypatch):
    monkeypatch.setattr("fund_signal.portfolio.build_plan", fake_plan)


def test_parse_codes_keep_zeroes_and_combine_duplicates():
    assert parse_positions("000001,1000\n000001 2000\n161725，300") == {
        "000001": 3000,
        "161725": 300,
    }
    assert parse_watchlist("000001，161725\n000001") == ["000001", "161725"]


def test_live_risk_blocks_buy_without_faking_prediction_or_spending_cash():
    reports = {"000001": report()}
    live = {"000001": {"pause_buy": True, "reasons": ["行业下跌暂停买入"], "gaps": []}}
    result = build_portfolio({}, 10000, reports, live_contexts=live)
    assert result["buy"] == 0
    assert result["cash_after"] == 10000
    assert result["rows"][0]["action"] == "不动"
    assert result["rows"][0]["accuracy"] == 0.65
    assert "行业下跌暂停买入" in result["rows"][0]["reasons"]


def test_live_risk_does_not_force_sell_or_cancel_user_cap():
    reports = {"000001": report()}
    live = {"000001": {"pause_buy": True, "reasons": ["风险提示"], "gaps": []}}
    result = build_portfolio({"000001": 2000}, 8000, reports, live_contexts=live)
    assert result["rows"][0]["amount"] == 0
    result = build_portfolio({"000001": 8000}, 2000, reports, live_contexts=live)
    assert result["rows"][0]["amount"] == -500


def test_missing_live_quote_prevents_new_buy_without_claiming_market_fell():
    live = {
        "000001": {
            "pause_buy": False,
            "buy_check_available": False,
            "reasons": ["行情待核验"],
            "gaps": ["行情未取得"],
        }
    }
    result = build_portfolio({}, 10000, {"000001": report()}, live_contexts=live)
    assert result["buy"] == 0
    assert "行情待核验" in result["rows"][0]["reasons"]


def test_absent_live_context_blocks_buy_but_preserves_legacy_and_cap_reduction():
    reports = {"000001": report()}
    assert build_portfolio({}, 10000, reports)["buy"] > 0
    missing = build_portfolio({}, 10000, reports, live_contexts={})
    assert missing["buy"] == 0
    assert "暂停新增申购" in " ".join(missing["rows"][0]["reasons"])
    assert "未取得实时背景" in " ".join(missing["gaps"])
    reduction = build_portfolio({"000001": 8000}, 2000, reports, live_contexts={})
    assert reduction["sell"] == 500


def test_missing_one_context_cannot_borrow_another_funds_clearance():
    live = {"000001": {"pause_buy": False, "reasons": [], "gaps": []}}
    result = build_portfolio(
        {}, 10000, {"000001": report(), "000002": report("000002")}, live_contexts=live
    )
    assert result["rows"][0]["amount"] > 0
    assert result["rows"][1]["amount"] == 0


def test_export_contains_sector_exposure_and_unknown_amount():
    from fund_signal.portfolio import portfolio_markdown

    result = build_portfolio({"000001": 1000}, 1000, {})
    result["sector_exposure"] = {
        "rows": [
            {
                "行业": "白酒",
                "按披露折算金额（元）": 500,
                "占输入总资产": 0.25,
                "涉及基金数": 1,
                "来源及披露日期": "000001（披露2026-09-30）",
            }
        ],
        "matched": 500,
        "unmapped": 500,
        "note": "不等于当前实际行业仓位。",
    }
    text = portfolio_markdown(result)
    assert "组合行业集中度" in text
    assert "25.0%" in text and "2026-09-30" in text
    assert "持仓未匹配部分：500.00元" in text


def test_live_context_replaces_obsolete_gap_but_preserves_legacy_paths():
    reports = {"000001": report()}
    live = {
        "000001": {
            "pause_buy": False,
            "reasons": ["事件已接入，仅供复查"],
            "gaps": ["行业实物量未取得"],
        }
    }
    result = build_portfolio({}, 10000, reports, live_contexts=live)
    text = " ".join(result["rows"][0]["reasons"] + result["gaps"])
    assert "事件已接入" in text and "行业实物量未取得" in text
    assert "全球重大事件、贸易量、行业供需和板块成交量尚未接入" not in text
    assert "当前尚未纳入该板块的全球重大事件" not in text


@pytest.mark.parametrize("text", ["1 100", "000001 -1", "000001 nan", "000001 inf", "000001"])
def test_bad_holdings(text):
    with pytest.raises(ValueError):
        parse_positions(text)


def test_missing_held_fund_kept_in_assets_and_not_sold():
    result = build_portfolio({"000001": 8000}, 2000, {}, errors={"000001": "超时"})
    assert result["total"] == 10000
    assert result["rows"][0]["current"] == 8000
    assert result["rows"][0]["amount"] == 0
    assert "超时" in " ".join(result["rows"][0]["reasons"])


def test_buys_use_only_cash_above_reserve_and_include_fees():
    reports = {c: report(c) for c in ["000001", "000002", "000003"]}
    result = build_portfolio({}, 10000, reports, reserve=0.8, fee_rate=0.02)
    assert result["buy"] > 0
    assert result["buy"] + result["fee_budget"] <= 2000.001
    assert result["cash_after"] >= 8000 - 0.001
    assert sum(r["amount"] for r in result["rows"]) == pytest.approx(result["buy"])


def test_pending_redemption_not_reused():
    reports = {c: report(c) for c in ["000001", "000002"]}
    result = build_portfolio({"000001": 10000}, 0, reports)
    assert result["sell"] > 0
    assert result["buy"] == 0
    assert result["cash_after"] == 0
    assert all(r["amount"] <= 0 for r in result["rows"])


@pytest.mark.parametrize("change", ["evidence", "adjusted", "type", "stale", "edge"])
def test_unverified_never_buys(change):
    r = report(fresh=change != "stale", equity=change != "type")
    if change == "evidence":
        r["research"].evidence = False
    if change == "adjusted":
        r["prepared"].adjusted = False
    if change == "edge":
        r["ledger"].strategy_metrics["n_trades"] = 1
    result = build_portfolio({}, 10000, {"000001": r})
    assert result["buy"] == 0


def test_short_money_never_buys_and_has_reason():
    result = build_portfolio({}, 10000, {"000001": report()}, near_term=True)
    assert result["buy"] == 0
    assert "近期" in " ".join(result["rows"][0]["reasons"])


def test_budget_scale_independent_of_input_order():
    reports = {c: report(c) for c in ["000001", "000002", "000003"]}
    a = build_portfolio({}, 10000, reports, reserve=0.95)
    b = build_portfolio({}, 10000, dict(reversed(list(reports.items()))), reserve=0.95)
    assert {r["code"]: r["amount"] for r in a["rows"]} == {
        r["code"]: r["amount"] for r in b["rows"]
    }


def test_same_index_only_one_candidate_can_receive_new_money():
    a, b = report("000001"), report("000002")
    a["profile"]["name"] = "某沪深300ETF联接A"
    b["profile"]["name"] = "另一沪深300ETF联接A"
    result = build_portfolio({}, 10000, {"000001": a, "000002": b})
    assert sum(r["amount"] > 0 for r in result["rows"]) == 1


@pytest.mark.parametrize("cash", [-1, float("nan"), float("inf")])
def test_invalid_cash(cash):
    with pytest.raises(ValueError):
        build_portfolio({}, cash, {})


def test_failed_candidate_remains_visible():
    result = build_portfolio({}, 10000, {}, errors={"000008": "网络不可用"})
    assert result["rows"][0]["code"] == "000008"
    assert result["rows"][0]["action"] == "不动"


def test_real_decision_honors_stale_nav_and_fresh_concentration(monkeypatch):
    from fund_signal.decision import build_plan as real_plan

    monkeypatch.setattr("fund_signal.portfolio.build_plan", real_plan)
    r = report()
    result = build_portfolio({"000001": 10000}, 0, {"000001": r})
    assert result["sell"] == 500
    r = report(fresh=False)
    result = build_portfolio({"000001": 10000}, 0, {"000001": r})
    assert result["sell"] == 0


def test_actual_decision_positive_signal_still_respects_cash_and_step(monkeypatch):
    from fund_signal.decision import build_plan as real_plan

    monkeypatch.setattr("fund_signal.portfolio.build_plan", real_plan)
    result = build_portfolio({}, 10000, {"000001": report()}, reserve=0.98)
    assert result["buy"] > 0
    assert result["buy"] + result["fee_budget"] <= 200
    assert result["cash_after"] >= 9800


def test_same_period_correlation_and_minimum_samples():
    from fund_signal.portfolio import correlation_table

    a, b = report(), report("000002")
    a["prepared"].nav.loc[::3, "nav"] *= 1.01
    b["prepared"].nav = a["prepared"].nav.copy().iloc[::2].copy()
    table = correlation_table({"000001": 100, "000002": 100}, {"000001": a, "000002": b})
    assert table.iloc[0]["收益相关性"] == pytest.approx(1)
    assert table.iloc[0]["共同收益样本"] == 74
    b["prepared"].nav = b["prepared"].nav.tail(20)
    table = correlation_table({"000001": 100, "000002": 100}, {"000001": a, "000002": b})
    assert table.iloc[0]["收益相关性"] is None


def test_catalogue_deterministic_and_no_performance_ranking(monkeypatch):
    import json

    from fund_signal.portfolio_service import discover_candidates

    rows = [
        ["000002", "", "某沪深300ETF联接A", "指数型-股票"],
        ["000001", "", "另一沪深300ETF联接A", "指数型-股票"],
        ["000000", "", "某沪深300增强联接A", "指数型-股票"],
        ["000003", "", "某沪深300ETF联接C", "指数型-股票"],
    ]
    monkeypatch.setattr(
        "fund_signal.portfolio_service._get_text", lambda url: f"var r={json.dumps(rows)};"
    )
    assert discover_candidates() == [
        {"code": "000001", "name": "另一沪深300ETF联接A", "group": "沪深300"}
    ]


def test_partial_collection_preserves_errors_and_progress(monkeypatch):
    from fund_signal.portfolio_service import collect_reports

    def analyze(code, horizon):
        if code == "000001":
            raise TimeoutError("超时")
        return report(code)

    monkeypatch.setattr(
        "fund_signal.portfolio_service.discover_candidates",
        lambda: [{"code": "000002", "name": "示例", "group": "中证500"}],
    )
    events = []
    reports, errors, warnings, catalogue = collect_reports(
        {"000001": 1000},
        [],
        20,
        auto=True,
        analyze=analyze,
        progress=lambda *args: events.append(args),
    )
    assert list(reports) == ["000002"]
    assert errors == {"000001": "超时"}
    assert not warnings
    assert len(catalogue) == 1
    assert events[-1] == (2, 2, "")


def test_portfolio_page_runs_preserves_navigation_and_rejects_bad_input(monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("fund_signal.easy_service.analyze_code", lambda code, days: report(code))
    # 离线确定性：AppTest 不触发真实联网；真实联网由 scripts/qa_live_portfolio.cjs 覆盖。
    monkeypatch.setattr("fund_signal.live_service.collect_live", lambda profiles: {})
    app = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120).run()
    at.switch_page("portfolio_app.py").run()
    assert not at.exception
    at.text_area(key="pf_positions").set_value("000001 10000")
    at.number_input(key="pf_cash").set_value(2000)
    at.checkbox(key="pf_auto").set_value(False)
    at.checkbox(key="pf_force").set_value(True)
    at.button(key="pf_run").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error
    result = at.session_state["portfolio_result"]
    assert result["total"] == 12000
    assert result["sell"] == 600
    assert "接下来怎么做" in "\n".join(m.value for m in at.markdown)
    at.switch_page("easy_app.py").run()
    at.switch_page("portfolio_app.py").run()
    assert at.session_state["portfolio_result"]["total"] == 12000
    at.text_area(key="pf_positions").set_value("错误")
    at.button(key="pf_run").click().run()
    assert any("6位" in e.value for e in at.error)
    assert "portfolio_result" not in at.session_state
    at.switch_page("advanced_app.py").run()
    assert any(s.label == "模型类型" for s in at.selectbox)
