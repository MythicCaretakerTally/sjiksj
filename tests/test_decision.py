# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from fund_signal.decision import build_plan


def make_plan(**kwargs):
    nav = pd.DataFrame(
        {"date": pd.bdate_range(end="2026-11-06", periods=350), "nav": np.linspace(1, 2, 350)}
    )
    args = dict(
        nav=nav,
        prob=0.65,
        horizon=5,
        current_weight=0.1,
        capital=10000,
        limit=0.25,
        max_step=0.05,
        adjusted=True,
        evidence=True,
        net_edge=True,
        latest_date="2026-11-06",
        now="2026-11-07",
    )
    return build_plan(**(args | kwargs))


def test_valid_plan_limits_target_and_first_step():
    plan = make_plan()
    assert "加仓" in plan["headline"]
    assert plan["position"]["target"] == 0.25
    assert plan["position"]["next_weight"] == pytest.approx(0.15)
    assert plan["position"]["amount"] == pytest.approx(500)
    assert "20日均线" in plan["entry_condition"]
    assert "保证" in plan["invalidates"]


@pytest.mark.parametrize("reason", ["adjusted", "evidence", "net_edge"])
def test_weak_evidence_does_not_invent_a_trade(reason):
    plan = make_plan(**{reason: False})
    assert plan["position"]["target"] is None
    assert plan["position"]["amount"] is None
    assert "等待" in plan["headline"] or "观察" in plan["headline"]
    assert plan["why"]


def test_uncertain_probability_is_not_called_bullish_or_bearish():
    plan = make_plan(prob=0.49, evidence=False)
    assert plan["direction"] == "方向不清"
    assert "追加" in plan["today"]
    assert plan["position"]["amount"] is None


def test_risk_limit_is_distinct_from_forecast_and_no_buy_without_edge():
    plan = make_plan(current_weight=0.6, limit=0.3, evidence=False)
    assert "超仓" in plan["headline"]
    assert plan["position"]["basis"] == "用户自设仓位上限，不是模型预测"
    assert plan["position"]["target"] == 0.3
    assert plan["position"]["next_weight"] == pytest.approx(0.55)
    assert plan["position"]["amount"] == pytest.approx(-500)
    assert plan["risk_excess_amount"] == 3000


@pytest.mark.parametrize("date", ["2026-09-22", "2026-11-09"])
def test_stale_or_future_data_never_produces_today_trade(date):
    nav = pd.DataFrame(
        {"date": pd.bdate_range(end=date, periods=350), "nav": np.linspace(1, 2, 350)}
    )
    plan = make_plan(nav=nav, latest_date=date, current_weight=0.7)
    assert plan["position"]["amount"] is None
    assert plan["position"]["target"] is None
    assert "更新" in plan["headline"] or "核对" in plan["headline"]


def test_no_future_nav_used_in_narrative():
    plan = make_plan()
    nav = pd.DataFrame(
        {"date": pd.bdate_range(end="2026-11-06", periods=350), "nav": np.linspace(1, 2, 350)}
    )
    nav = pd.concat(
        [nav, pd.DataFrame({"date": [pd.Timestamp("2026-11-09")], "nav": [1000]})],
        ignore_index=True,
    )
    assert make_plan(nav=nav)["market"] == plan["market"]


@pytest.mark.parametrize(
    "kw",
    [
        {"capital": float("nan")},
        {"limit": -0.1},
        {"max_step": 0},
        {"current_weight": 1.1},
        {"prob": 1.1},
    ],
)
def test_reject_bad_inputs(kw):
    with pytest.raises(ValueError):
        make_plan(**kw)


def test_weak_market_blocks_new_buy_but_does_not_force_sell():
    context = {"status": "risk", "asof": "2026-11-06", "label": "多个指数偏弱"}
    plan = make_plan(market=context, equity_fund=True)
    assert plan["position"]["amount"] == 0
    assert "追加" in plan["headline"]
    assert plan["position"]["target"] == 0.1


def test_strong_market_never_overrides_missing_model_evidence():
    context = {"status": "supportive", "asof": "2026-11-06", "label": "多个指数偏强"}
    plan = make_plan(market=context, equity_fund=True, evidence=False)
    assert plan["position"]["amount"] is None


def test_market_guard_only_applies_to_confirmed_equity_fund():
    context = {"status": "risk", "asof": "2026-11-06", "label": "多个指数偏弱"}
    assert make_plan(market=context)["position"]["amount"] == pytest.approx(500)


def test_market_data_unavailable_or_future_blocks_equity_add():
    context = {"status": "supportive", "asof": "2026-11-09", "label": "未来环境"}
    plan = make_plan(market=context, equity_fund=True)
    assert plan["position"]["amount"] is None
    assert "核对" in plan["headline"]
