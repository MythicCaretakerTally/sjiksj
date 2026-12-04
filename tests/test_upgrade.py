# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""改进版的时序隔离、逐日记账与留出段纪律。"""

import numpy as np
import pandas as pd
import pytest

from fund_signal import model as md
from fund_signal.metrics import performance_metrics


def test_first_day_loss_is_drawdown():
    assert performance_metrics([-0.1, 0, 0])["max_drawdown"] == pytest.approx(-0.1)


def test_inner_calibration_has_gap(dataset):
    x = dataset.frame[dataset.feature_names]
    y = dataset.frame.label.astype(int)
    wf = md.walk_forward_validate(
        x, y, model_type="logistic", n_splits=2, calibrate=True, embargo=5, verbose=False
    )
    for fold in wf.fold_metrics:
        core_end = x.index.get_loc(pd.Timestamp(fold["core_end"]))
        cal_start = x.index.get_loc(pd.Timestamp(fold["calibration_start"]))
        assert cal_start - core_end > 5


def test_purge_never_silently_disabled(dataset):
    x = dataset.frame[dataset.feature_names].iloc[:150]
    y = dataset.frame.label.astype(int).iloc[:150]
    with pytest.raises(ValueError, match="净化"):
        md.walk_forward_validate(x, y, model_type="logistic", embargo=30, verbose=False)


def test_holding_account_does_not_compound_overlapping_labels():
    from fund_signal.backtest import backtest_holding

    dates = pd.bdate_range("2020-01-01", periods=32)
    nav = pd.DataFrame({"date": dates, "nav": 1.01 ** np.arange(32)})
    prob = pd.Series(1.0, index=dates[:21])
    bt = backtest_holding(prob, nav, horizon=5, cost_bps=0)
    # 入场位置1，最后一次入场21、出场26，共25个收益日。
    assert bt.benchmark_metrics["total_return"] == pytest.approx(1.01**25 - 1)
    assert bt.strategy_metrics["total_return"] == pytest.approx(1.01**25 - 1)
    assert bt.daily.index.is_unique
    assert bt.strategy_metrics["n_trades"] == 2  # 连续持有，只开仓与最终平仓


def test_holding_charges_exit_and_flat_is_cash():
    from fund_signal.backtest import backtest_holding

    dates = pd.bdate_range("2020-01-01", periods=20)
    nav = pd.DataFrame({"date": dates, "nav": np.ones(20)})
    prob = pd.Series(0.9, index=dates[:6])
    bt = backtest_holding(prob, nav, horizon=5, cost_bps=15)
    assert bt.daily.turnover.sum() == 2
    assert bt.strategy_metrics["total_return"] == pytest.approx((1 - 0.0015) ** 2 - 1)
    flat = backtest_holding(prob * 0, nav, horizon=5, cost_bps=15)
    assert flat.strategy_metrics["total_return"] == 0


def test_research_selection_cannot_see_holdout(dataset):
    from fund_signal.research import CANDIDATES, select_candidate

    x = dataset.frame[dataset.feature_names]
    y = dataset.frame.label.astype(int)
    split = int(len(x) * 0.8)
    a, table_a = select_candidate(x.iloc[: split - 5], y.iloc[: split - 5], horizon=5)
    changed = y.copy()
    changed.iloc[split:] = 1 - changed.iloc[split:]
    b, table_b = select_candidate(x.iloc[: split - 5], changed.iloc[: split - 5], horizon=5)
    assert a == b
    pd.testing.assert_frame_equal(table_a, table_b)
    assert len(CANDIDATES) == 5


def test_latest_uses_same_calibrator(dataset):
    from fund_signal.model import fit_temporal_model

    x = dataset.frame[dataset.feature_names]
    y = dataset.frame.label.astype(int)
    fitted = fit_temporal_model(x, y, model_type="logistic", embargo=5)
    raw = fitted.model.predict_proba(dataset.latest)[:, 1]
    expected = md.apply_calibrator(fitted.calibrator, raw)
    np.testing.assert_allclose(fitted.predict(dataset.latest), expected)
    assert fitted.calibrator is not None
