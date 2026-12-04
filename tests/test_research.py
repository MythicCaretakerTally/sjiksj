# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""研究入口的时间边界和固定决策规则。"""

import numpy as np
import pandas as pd
import pytest

from fund_signal import research
from fund_signal.config import Config
from fund_signal.pipeline import run_analysis


@pytest.fixture(scope="module")
def research_result():
    from fund_signal.data import load_sample_index, load_sample_nav

    return research.run_research(load_sample_nav("161725"), load_sample_index(), horizon=5)


def test_holdout_starts_after_development_and_gap(research_result):
    r = research_result
    index = r.dataset.frame.index
    assert index.get_loc(r.predictions.index[0]) - index.get_loc(r.development_end) == r.horizon + 1
    assert r.predictions.index.is_unique
    assert set(r.predictions.columns) == {"selected", "baseline", "reference", "actual"}
    assert r.threshold == 0.55
    assert len(r.predictions) == len(index) - int(len(index) * 0.8)
    assert r.backtest.daily.end_position.iloc[-1] == 0


def test_test_labels_never_used_before_they_mature(research_result):
    r = research_result
    index = r.dataset.frame.index
    for row in r.folds.to_dict("records"):
        end = index.get_loc(pd.Timestamp(row["训练截止"]))
        start = index.get_loc(pd.Timestamp(row["测试起点"]))
        assert end + r.horizon + 1 <= start


def test_scores_match_all_predictions(research_result):
    r = research_result
    for key in ["selected", "baseline", "reference"]:
        accuracy = ((r.predictions[key] >= 0.5) == r.predictions.actual).mean()
        assert r.scores.loc[key, "accuracy"] == pytest.approx(accuracy)
    assert r.nonoverlap["n"] == len(r.predictions.iloc[:: r.horizon])
    assert np.isfinite(r.edge_interval).all()


def test_train_ratio_really_changes_pipeline():
    outputs = [
        run_analysis(
            Config(
                model_type="logistic",
                train_ratio=ratio,
                n_splits=2,
                calibrate=False,
                realtime=False,
            ),
            data_source="local",
        )
        for ratio in [0.5, 0.8]
    ]
    assert outputs[1].wf.fold_metrics[0]["n_train"] > outputs[0].wf.fold_metrics[0]["n_train"]
    assert outputs[0].wf.calibrate_method == "none"


def test_holding_uses_only_decision_dates_no_intraperiod_reaction():
    from fund_signal.backtest import backtest_holding

    dates = pd.bdate_range("2020-01-01", periods=25)
    nav = pd.DataFrame({"date": dates, "nav": np.linspace(1, 1.2, 25)})
    first = pd.Series(0.9, index=dates[:11])
    changed = first.copy()
    changed.iloc[1:5] = 0.1  # 持有期内信号改变，不能偷偷提前退出
    a = backtest_holding(first, nav, horizon=5)
    b = backtest_holding(changed, nav, horizon=5)
    pd.testing.assert_frame_equal(a.daily, b.daily)
