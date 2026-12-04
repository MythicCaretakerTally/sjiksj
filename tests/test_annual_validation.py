import numpy as np
import pandas as pd
import pytest

from fund_signal.annual_validation import validate_year
from fund_signal.research import CANDIDATES


def nav():
    dates = pd.bdate_range("2015-01-01", "2023-12-29")
    rng = np.random.default_rng(27)
    return pd.DataFrame(
        {
            "date": dates,
            "nav": np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates)))),
        }
    )


@pytest.fixture
def baseline_only(monkeypatch):
    def choose(X, y, horizon):
        return CANDIDATES[0], pd.DataFrame({"key": ["prior"], "n": [len(X)]})

    monkeypatch.setattr("fund_signal.annual_validation.select_candidate", choose)


def test_training_labels_mature_before_each_forecast_and_year(baseline_only):
    result = validate_year(nav(), year=2021, horizon=20)
    assert result.summary["status"] == "ok"
    folds = result.folds
    assert (pd.to_datetime(folds.label_until) < pd.to_datetime(folds.test_start)).all()
    assert pd.Timestamp(result.summary["selection_label_until"]) < pd.Timestamp("2021-01-01")
    assert result.predictions.index.min().year == 2021
    assert result.predictions.exit_date.max() <= pd.Timestamp("2021-12-31")
    assert result.ledger.daily.index.max().year == 2021
    assert result.ledger.daily.shares.iloc[-1] == 0
    assert result.summary["trades"] == 0
    assert result.summary["strategy_return"] == 0


def test_future_year_data_cannot_change_past_predictions_or_account(baseline_only):
    raw = nav()
    changed = raw.copy()
    changed.loc[changed.date >= "2022-01-01", "nav"] *= 4
    one = validate_year(raw, year=2021, horizon=5)
    two = validate_year(changed, year=2021, horizon=5)
    pd.testing.assert_frame_equal(one.predictions, two.predictions)
    pd.testing.assert_frame_equal(one.ledger.daily, two.ledger.daily)


def test_incomplete_or_short_year_reported_instead_of_omitted(baseline_only):
    incomplete = validate_year(nav().query("date <= '2021-06-30'"), year=2021, horizon=5)
    assert incomplete.summary["status"] == "partial"
    assert incomplete.summary["end"] <= "2021-06-30"
    short = validate_year(nav().query("date >= '2021-01-01'"), year=2021, horizon=60)
    assert short.summary["status"] == "insufficient"
    assert short.predictions.empty
    assert short.summary["reason"]


def test_constant_allocation_comparison_has_real_costs(baseline_only):
    result = validate_year(nav(), year=2021, horizon=5)
    assert "cap_hold_return" in result.summary
    assert result.cap_ledger.daily.index.equals(result.ledger.daily.index)
    assert result.cap_ledger.daily.cost.sum() > 0
    assert result.summary["full_hold_return"] == result.ledger.benchmark_metrics["total_return"]


@pytest.mark.parametrize("kw", [{"year": 2100}, {"horizon": 0}, {"cost_bps": -1}])
def test_bad_parameters_rejected(kw):
    with pytest.raises(ValueError):
        validate_year(nav(), **(dict(year=2021, horizon=5) | kw))
