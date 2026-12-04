# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd

from fund_signal.market_context import market_context


def prices(up=True, end="2026-11-06"):
    return pd.DataFrame(
        {
            "date": pd.bdate_range(end=end, periods=180),
            "close": np.linspace(100, 150 if up else 70, 180),
        }
    )


def test_market_weakness_requires_multiple_indexes():
    result = market_context(
        {"沪深300": prices(False), "中证500": prices(False), "创业板": prices()},
        asof="2026-11-06",
        now="2026-11-08",
    )
    assert result["status"] == "risk"
    assert result["valid"] == 3
    assert "不代表" in result["explanation"]


def test_one_index_not_called_whole_market():
    result = market_context({"沪深300": prices()}, asof="2026-11-06", now="2026-11-08")
    assert result["status"] == "unavailable"
    assert result["valid"] == 1


def test_stale_market_is_not_a_current_signal():
    result = market_context(
        {"a": prices(end="2026-09-22"), "b": prices(end="2026-09-22")},
        asof="2026-11-06",
        now="2026-11-08",
    )
    assert result["valid"] == 0
    assert result["status"] == "unavailable"


def test_future_price_never_changes_past_context():
    original = prices()
    changed = pd.concat(
        [
            original,
            pd.DataFrame({"date": [pd.Timestamp("2026-11-09")], "close": [1]}),
        ]
    )
    kwargs = dict(asof="2026-11-06", now="2026-11-08")
    assert market_context({"a": original, "b": original}, **kwargs) == market_context(
        {"a": changed, "b": changed}, **kwargs
    )


def test_bad_index_is_reported_not_silently_filled():
    bad = prices()
    bad.loc[20, "close"] = np.nan
    result = market_context(
        {"a": bad, "b": prices(), "c": prices()}, asof="2026-11-06", now="2026-11-08"
    )
    assert result["valid"] == 2
    assert any("a" in message for message in result["warnings"])
    assert len(result["rows"]) == 2
