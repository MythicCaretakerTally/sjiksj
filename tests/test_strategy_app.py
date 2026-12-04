# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from fund_signal.data import load_sample_nav
from fund_signal.nav_quality import prepare_nav

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_enhanced_page_retains_old_navigation():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.switch_page("strategy_app.py").run()
    assert not at.exception
    assert "长短期策略" in at.title[0].value
    assert {"短期", "中期", "长期"} == set(at.multiselect(key="v2_periods").value)
    at.multiselect(key="v2_periods").set_value([])
    at.button(key="v2_run").click().run()
    assert not at.exception
    assert any("至少选择" in e.value for e in at.error)


def test_enhanced_page_runs_three_periods_and_hides_stale_settings():
    at = AppTest.from_file(str(APP), default_timeout=240).run()
    at.switch_page("strategy_app.py").run()
    at.button(key="v2_run").click().run(timeout=240)
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert len(at.session_state["v2_report"]["results"]) == 3
    text = "\n".join(m.value for m in at.markdown)
    assert "本次不输出目标仓位" in text
    assert "现在怎么做" in text
    assert "何时加仓" in text
    assert "什么情况需要改变判断" in text
    assert at.radio(key="v3_focus").value == "短期"
    at.radio(key="v3_focus").set_value("长期").run()
    assert not at.exception
    assert any("长期：先更新" in s.value for s in at.subheader)
    at.slider(key="v3_limit").set_value(20).run()
    assert not at.exception
    assert not any("旧结果已隐藏" in w.value for w in at.warning)
    assert "前 20%" not in text
    at.slider(key="v2_current").set_value(40).run()
    assert not at.exception
    assert not any("旧结果已隐藏" in w.value for w in at.warning)
    at.number_input(key="v2_cost").set_value(100.0).run()
    assert any("旧结果已隐藏" in w.value for w in at.warning)
    at.button(key="v2_clear").click().run()
    assert "v2_report" not in at.session_state


def test_online_analysis_uses_verified_nav_and_market_without_removing_controls(monkeypatch):
    raw = load_sample_nav("000001").tail(1000).copy()
    raw["date"] = pd.bdate_range(end="2026-11-06", periods=len(raw))
    prepared = prepare_nav(raw.assign(cash_dividend=0.0, split_ratio=1.0))
    market = {
        name: prepared.nav.rename(columns={"nav": "close"})
        for name in ["沪深300", "中证500", "创业板指"]
    }
    monkeypatch.setattr("fund_signal.online_data.fetch_prepared_nav", lambda code: prepared)
    monkeypatch.setattr("fund_signal.online_data.fetch_market_history", lambda: (market, []))
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.switch_page("strategy_app.py").run()
    at.radio(key="v2_source").set_value("联网获取").run()
    at.multiselect(key="v2_periods").set_value(["短期"]).run()
    at.button(key="v2_run").click().run(timeout=180)
    assert not at.exception
    assert not at.error
    assert at.session_state["v2_report"]["prepared"].adjusted
    text = "\n".join(m.value for m in at.markdown)
    assert "A股环境" in text
    assert "不等于全A股广度" in text
    at.selectbox(key="v4_equity").set_value("A股股票 / 偏股基金（检查新增仓位）").run()
    assert not at.exception
    assert not any("旧结果已隐藏" in w.value for w in at.warning)
