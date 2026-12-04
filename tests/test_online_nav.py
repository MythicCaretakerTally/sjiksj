# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import json

import pandas as pd
import pytest

from fund_signal.nav_quality import prepare_nav
from fund_signal.online_data import attach_events, fetch_prepared_nav, parse_nav_script


def nav():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-11-04", "2026-11-05", "2026-11-06"]),
            "nav": [1, 0.9, 0.45],
            "event_hint": ["", "分红：每10份派现金元", "拆分"],
        }
    )


def tables():
    return [
        pd.DataFrame({"除息日": ["2026-11-05"], "每10份分红": ["每10份派现金1.0000元"]}),
        pd.DataFrame({"拆分折算日": ["2026-11-06"], "拆分折算比例": ["1:2.0000"]}),
    ]


def test_source_10_shares_dividend_and_split_are_adjusted():
    enriched = attach_events(nav(), tables())
    prepared = prepare_nav(enriched)
    assert prepared.adjusted
    assert prepared.nav.nav.tolist() == pytest.approx([1, 1, 1])


def test_each_share_dividend_supported():
    ts = tables()
    ts[0] = pd.DataFrame({"除息日": ["2026-11-05"], "分红": ["每份派现金0.1000元"]})
    assert attach_events(nav(), ts).cash_dividend.tolist() == [0, 0.1, 0]


@pytest.mark.parametrize("kind", ["missing", "unknown", "wrong_date", "duplicate"])
def test_events_cannot_be_guessed(kind):
    ts = tables()
    if kind == "missing":
        ts = ts[:1]
    elif kind == "unknown":
        ts[0].iloc[0, 1] = "送现金若干"
    elif kind == "wrong_date":
        ts[0].iloc[0, 0] = "2026-11-07"
    else:
        ts[0] = pd.concat([ts[0], ts[0]])
    with pytest.raises(ValueError):
        attach_events(nav(), ts)


def test_explicit_empty_events_are_allowed_but_not_unrecognized_page():
    raw = nav().assign(event_hint="")
    ts = [
        pd.DataFrame({"除息日": ["暂无分红信息!"], "分红": ["暂无分红信息!"]}),
        pd.DataFrame({"拆分折算日": ["暂无拆分信息!"], "拆分折算比例": ["暂无拆分信息!"]}),
    ]
    assert prepare_nav(attach_events(raw, ts)).adjusted
    with pytest.raises(ValueError):
        attach_events(raw, [pd.DataFrame({"错误": [1]})])


def test_unmatched_source_event_hint_rejects_false_completeness():
    raw = nav()
    raw.loc[0, "event_hint"] = "分红"
    with pytest.raises(ValueError):
        attach_events(raw, tables())


def test_nav_script_is_json_only_and_shanghai_dates():
    rows = [{"x": 1793894400000, "y": 0.978, "unitMoney": ""}]
    out = parse_nav_script("var Data_netWorthTrend = " + json.dumps(rows) + ";")
    assert out.date.iloc[0] == pd.Timestamp("2026-11-06")
    assert out.nav.iloc[0] == 0.978
    with pytest.raises(ValueError):
        parse_nav_script("var Data_netWorthTrend = [run_code()];")


def test_event_fetch_failure_preserves_raw_but_not_adjusted(monkeypatch):
    rows = [{"x": 1793894400000, "y": 0.978, "unitMoney": ""}]

    def read(url):
        if "pingzhongdata" in url:
            return "var Data_netWorthTrend = " + json.dumps(rows) + ";"
        raise TimeoutError("events timed out")

    monkeypatch.setattr("fund_signal.online_data._get_text", read)
    result = fetch_prepared_nav("000001")
    assert not result.adjusted
    assert result.raw.nav.iloc[0] == 0.978
    assert any("timed out" in note for note in result.notes)
