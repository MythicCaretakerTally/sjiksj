# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import pytest

from fund_signal.exposure import sector_exposure


def context(*weights, asof="2026-09-30"):
    return {
        "holdings_asof": asof,
        "sectors": [{"name": name, "weight": weight} for name, weight in weights],
    }


def test_shared_sector_aggregates_by_invested_amount_and_keeps_unknown():
    result = sector_exposure(
        {"000001": 6000, "000002": 2000, "000003": 1000},
        10000,
        {"000001": context(("白酒", 0.5), ("银行", 0.1)), "000002": context(("白酒", 0.8))},
        now="2026-11-08",
    )
    top = result["rows"][0]
    assert top["行业"] == "白酒"
    assert top["按披露折算金额（元）"] == 4600
    assert top["占输入总资产"] == pytest.approx(0.46)
    assert top["涉及基金数"] == 2
    assert result["matched"] == 5200
    assert result["unmapped"] == 3800
    assert result["excluded"] == ["000003"]
    assert "2026-09-30" in top["来源及披露日期"]


@pytest.mark.parametrize(
    "data",
    [
        context(("白酒", 0.9), asof="2026-06-30"),
        context(("白酒", 0.9), asof="2026-12-31"),
        context(("白酒", float("nan"))),
        context(("白酒", -0.1)),
        context(("白酒", 0.8), ("银行", 0.3)),
        context(("白酒", 0.4), ("白酒", 0.4)),
        context(("白酒", 0.5), asof=None),
        {},
    ],
)
def test_invalid_or_stale_disclosure_is_not_treated_as_zero_risk(data):
    result = sector_exposure({"000001": 1000}, 2000, {"000001": data}, now="2026-11-08")
    assert result["rows"] == []
    assert result["unmapped"] == 1000
    assert result["excluded"] == ["000001"]


def test_cash_and_unheld_candidates_are_not_industry_exposure():
    result = sector_exposure(
        {"000001": 0},
        10000,
        {"000002": context(("白酒", 1))},
        now="2026-11-08",
    )
    assert result["rows"] == []
    assert result["unmapped"] == 0
    assert result["excluded"] == []
