# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from fund_signal.features import build_dataset
from fund_signal.nav_quality import prepare_nav
from fund_signal.strategy import POLICIES, latest_action, simulate_policy, target_weight


def nav_frame(n=900):
    rng = np.random.default_rng(12)
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-01", periods=n),
            "nav": np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))),
        }
    )


def test_dividend_and_split_total_return():
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=3),
            "nav": [1.0, 0.9, 0.45],
            "cash_dividend": [0.0, 0.1, 0.0],
            "split_ratio": [1.0, 1.0, 2.0],
        }
    )
    out = prepare_nav(raw)
    assert out.adjusted
    assert out.nav.nav.tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert out.raw.nav.tolist() == [1.0, 0.9, 0.45]


def test_unknown_dividends_not_called_adjusted():
    assert not prepare_nav(nav_frame()).adjusted


@pytest.mark.parametrize("kind", ["duplicate", "future", "negative", "infinite", "mixed"])
def test_quality_rejects_ambiguous_data(kind):
    raw = nav_frame(10)
    if kind == "duplicate":
        raw.loc[1, "date"] = raw.loc[0, "date"]
    elif kind == "future":
        raw.loc[9, "date"] = pd.Timestamp.now() + pd.Timedelta(days=100)
    elif kind == "negative":
        raw.loc[1, "nav"] = -1
    elif kind == "infinite":
        raw.loc[1, "nav"] = np.inf
    else:
        raw["cash_dividend"] = 0.1
        raw["split_ratio"] = 2.0
    with pytest.raises(ValueError):
        prepare_nav(raw)


@pytest.mark.parametrize("horizon", [5, 20, 60])
def test_period_features_are_causal(horizon):
    nav = nav_frame()
    a = build_dataset(nav, horizon=horizon, feature_profile="period")
    b = build_dataset(nav.iloc[:700], horizon=horizon, feature_profile="period")
    pd.testing.assert_series_equal(a.frame.loc[b.frame.index[-1]], b.frame.iloc[-1])
    assert f"period_momentum_{horizon}" in a.feature_names
    base = build_dataset(nav, horizon=horizon)
    assert set(base.feature_names) < set(a.feature_names)
    assert any("252" in s for s in a.feature_names) == (horizon == 60)


def test_policy_caps_and_hysteresis():
    for policy in POLICIES.values():
        row = {"trend": 0.1, "vol": 0.2}
        assert 0 < target_weight(0.9, row, policy, 0) <= policy.cap
        assert target_weight(0.5, row, policy, 0) == 0
        assert target_weight(0.5, row, policy, 0.2) > 0
        assert target_weight(0.2, row, policy, 0.2) == 0


def test_ledger_tplus1_natural_drift_fees_and_exit():
    dates = pd.bdate_range("2020-01-01", periods=14)
    nav = pd.DataFrame({"date": dates, "nav": np.arange(14) + 10.0})
    prob = pd.Series(0.9, index=dates[:8])
    state = pd.DataFrame({"trend": 0.1, "vol": 0.1}, index=dates)
    r = simulate_policy(prob, nav, state, 5, cost_bps=15)
    d = r.daily
    assert d.index[0] == dates[1]
    assert d.iloc[0].strategy_ret < 0  # 成交日不能赚前一日涨幅
    assert d.iloc[-1].shares == 0
    assert d.iloc[-1].actual_weight == 0
    assert d.iloc[1].turnover == 0
    assert d.iloc[1].actual_weight > d.iloc[0].actual_weight  # 不偷偷每日再平衡
    assert d.equity.iloc[-1] == pytest.approx((1 + d.strategy_ret).prod())
    assert np.allclose(d.equity, d.cash + d.shares * d.price)
    assert d.cost.sum() > 0
    assert d.iloc[0].benchmark_ret < 0
    assert d.benchmark_equity.iloc[-1] == pytest.approx((1 + d.benchmark_ret).prod())


@pytest.mark.parametrize("flag", ["stale", "unadjusted", "no_evidence", "net_loss"])
def test_no_evidence_never_instructs_liquidation(flag):
    args = dict(
        prob=0.8,
        row={"trend": 0.1, "vol": 0.1},
        horizon=5,
        current_weight=0.4,
        adjusted=True,
        evidence=True,
        net_edge=True,
        latest_date=pd.Timestamp.now().normalize(),
    )
    if flag == "stale":
        args["latest_date"] = pd.Timestamp("2020-01-01")
    elif flag == "unadjusted":
        args["adjusted"] = False
    elif flag == "no_evidence":
        args["evidence"] = False
    else:
        args["net_edge"] = False
    action = latest_action(**args)
    assert action["action"] == "暂不依据模型加减仓"
    assert action["target"] is None
    assert action["reasons"]


def test_latest_action_can_add_hold_and_reduce_only_when_verified():
    common = dict(
        row={"trend": 0.1, "vol": 0.1},
        horizon=5,
        adjusted=True,
        evidence=True,
        net_edge=True,
        latest_date="2026-11-06",
        now="2026-11-07",
    )
    add = latest_action(prob=0.8, current_weight=0.0, **common)
    assert add["action"] == "可考虑分批加仓"
    assert add["target"] == pytest.approx(0.3)
    hold = latest_action(prob=0.5, current_weight=0.2, **common)
    assert hold["action"] == "保持当前仓位，等待下次评估"
    cut = latest_action(prob=0.2, current_weight=0.2, **common)
    assert cut["action"] == "可考虑按规则减仓"
    assert cut["target"] == 0.0


def test_historical_trades_do_not_change_when_future_probabilities_change():
    nav = nav_frame(90)
    dates = pd.DatetimeIndex(nav.date)
    probabilities = pd.Series(0.9, index=dates[:80])
    states = pd.DataFrame({"trend": 0.1, "vol": 0.1}, index=dates)
    a = simulate_policy(probabilities, nav, states, 5)
    changed = probabilities.copy()
    changed.iloc[40:] = 0.1
    b = simulate_policy(changed, nav, states, 5)
    pd.testing.assert_frame_equal(a.daily.loc[: dates[40]], b.daily.loc[: dates[40]])
    flat = simulate_policy(probabilities, nav, states, 5, model_enabled=False)
    assert flat.strategy_metrics["n_trades"] == 0
    assert flat.strategy_metrics["total_return"] == 0.0
