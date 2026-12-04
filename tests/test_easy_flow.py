from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from fund_signal.data import load_sample_index, load_sample_nav
from fund_signal.features import build_dataset
from fund_signal.nav_quality import prepare_nav
from fund_signal.research import select_candidate
from fund_signal.strategy import get_policy, policy_state, simulate_policy

APP = Path(__file__).resolve().parent.parent / "app.py"


@pytest.mark.parametrize("days", [1, 7, 15, 45, 120, 252])
def test_custom_days_supported_without_changing_existing_rules(days):
    raw = pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-01", periods=900),
            "nav": np.exp(np.cumsum(np.random.default_rng(4).normal(0.0003, 0.01, 900))),
        }
    )
    policy = get_policy(days)
    assert policy.horizon == days
    dataset = build_dataset(raw, horizon=days, feature_profile="period")
    assert not dataset.frame.empty
    result = simulate_policy(
        pd.Series(0.9, index=dataset.frame.index),
        raw,
        policy_state(raw, days),
        days,
    )
    assert result.daily.shares.iloc[-1] == 0


def test_accuracy_objective_is_explicit_and_holdout_still_separate(monkeypatch):
    from fund_signal.research import CANDIDATES

    def fake(X, y, current, candidate, horizon):
        return np.full(len(current), 0.6 if candidate == CANDIDATES[1] else 0.4), None

    monkeypatch.setattr("fund_signal.research._fit_predict", fake)
    X = pd.DataFrame({"x": np.arange(600)}, index=pd.bdate_range("2010-01-01", periods=600))
    selected, table = select_candidate(X, pd.Series(1, index=X.index), 7, objective="accuracy")
    assert selected == CANDIDATES[1]
    assert table.loc[table.key == selected.key, "accuracy"].iloc[0] == 1


def test_additional_easy_page_has_no_model_tuning_and_advanced_still_default():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert any(s.label == "模型类型" for s in at.selectbox)
    at.switch_page("easy_app.py").run()
    assert not at.exception
    assert "简易" in at.title[0].value
    assert at.text_input(key="easy_code").value == "000001"
    assert at.number_input(key="easy_days").value == 20
    assert not any("模型" in s.label for s in at.selectbox)
    at.text_input(key="easy_code").set_value("bad")
    at.button(key="easy_run").click().run()
    assert any("6位" in e.value for e in at.error)
    at.switch_page("advanced_app.py").run()
    assert any(s.label == "模型类型" for s in at.selectbox)


def test_code_only_flow_custom_days_and_all_pages(monkeypatch):
    raw = load_sample_nav("000001")
    prepared = prepare_nav(raw.assign(cash_dividend=0.0, split_ratio=1.0))
    benchmark = load_sample_index()
    monkeypatch.setattr("fund_signal.easy_service.fetch_prepared_nav", lambda code: prepared)
    monkeypatch.setattr(
        "fund_signal.easy_service.fetch_market_history",
        lambda: (
            {"沪深300": benchmark, "中证500": benchmark},
            [],
        ),
    )
    monkeypatch.setattr(
        "fund_signal.easy_service.fund_profile",
        lambda code: {
            "name": "测试基金",
            "type": "混合型-偏股",
            "equity": True,
        },
    )
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.switch_page("easy_app.py").run()
    at.number_input(key="easy_days").set_value(7)
    at.button(key="easy_run").click().run(timeout=180)
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error
    assert at.session_state["easy_report"]["research"].horizon == 7
    assert "现在怎么做" in "\n".join(m.value for m in at.markdown)
    assert "当前操作建议" in "\n".join(m.value for m in at.markdown)
    assert any(
        "查看预测概率与详细触发规则" == e.label and not e.proto.expanded for e in at.expander
    )
    assert at.checkbox(key="easy_positions").value is False
    at.checkbox(key="easy_positions").set_value(True).run()
    at.slider(key="easy_current").set_value(50).run()
    assert not at.exception
    assert at.session_state["easy_report"]["research"].horizon == 7
    at.button(key="easy_plan").click().run()
    assert not at.exception
    assert at.title[0].value == "操作策略"
    # AppTest不会为st.switch_page更新后续run的默认页哈希，显式固定页面继续交互。
    at.switch_page("plan_app.py").run()
    at.checkbox(key="easy_positions").set_value(True).run()
    at.slider(key="easy_current").set_value(50).run()
    assert not at.exception
    at.switch_page("history_app.py").run()
    assert not at.exception
    at.multiselect(key="easy_years").set_value([2024]).run()
    at.button(key="easy_validate").click().run(timeout=180)
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error
    assert len(at.session_state["easy_annual"]["results"]) == 1
    assert at.session_state["easy_annual"]["results"][0].summary["objective"] == "accuracy"
    at.switch_page("easy_app.py").run()
    assert at.number_input(key="easy_days").value == 7
    assert any("测试基金" in s.value for s in at.subheader)
