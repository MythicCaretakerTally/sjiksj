# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import json

import pandas as pd
import pytest

from fund_signal.live_context import (
    context_for_fund,
    parse_events,
    parse_holdings,
    parse_news,
    parse_quote,
    parse_trade,
)

NOW = pd.Timestamp("2026-11-08 16:00", tz="Asia/Shanghai")


def quote(pct=-1.2, date="2026-11-06 15:00", name="白酒Ⅱ", code="BK0896"):
    return {
        "code": code,
        "name": name,
        "pct": pct,
        "turnover": 123456789,
        "quote_time": str(pd.Timestamp(date, tz="Asia/Shanghai")),
        "source": "东方财富",
    }


def holdings_html():
    def box(date, code, weight):
        return (
            f'<div class="boxitem"><h4>截止至：<font>{date}</font></h4>'
            "<table><tr><th>股票代码</th><th>股票名称</th><th>占净值比例</th></tr>"
            f"<tr><td>{code}</td><td>测试股票</td><td>{weight}%</td></tr>"
            "</table></div>"
        )

    return box("2026-06-30", "600000", 10) + box("2026-09-30", "600519", 20)


def test_holdings_choose_latest_quarter_without_executing_js():
    text = "var apidata={content:" + json.dumps(holdings_html()) + ",arryear:[2026]};"
    result = parse_holdings(text, now=NOW)
    assert result["asof"] == "2026-09-30"
    assert result["rows"] == [{"code": "600519", "name": "测试股票", "weight": 0.2}]
    assert result["coverage"] == pytest.approx(0.2)


def test_holdings_keep_hk_code_and_no_future_quarter():
    text = (
        "var apidata={content:"
        + json.dumps(holdings_html().replace("600519", "00700").replace("2026-09-30", "2027-03-31"))
        + "};"
    )
    result = parse_holdings(text, now=NOW)
    assert result["asof"] == "2026-06-30"
    assert result["rows"][0]["code"] == "600000"


def test_holdings_do_not_turn_missing_into_empty_success():
    with pytest.raises(ValueError):
        parse_holdings('var apidata={content:"没有持仓表"};', now=NOW)


def test_quote_units_timestamp_and_industry():
    raw = {
        "f57": "600519",
        "f58": "贵州茅台",
        "f43": 1453,
        "f170": 0.07,
        "f48": 6199528289,
        "f86": int(pd.Timestamp("2026-11-06 15:00", tz="Asia/Shanghai").timestamp()),
        "f127": "白酒Ⅱ",
    }
    q = parse_quote(raw)
    assert q["pct"] == 0.07  # 百分点，不再除100
    assert q["turnover"] == 6199528289  # 元
    assert q["industry"] == "白酒Ⅱ"
    assert q["quote_time"].startswith("2026-11-06 15:00")


@pytest.mark.parametrize("field,value", [("f170", "-"), ("f86", 0), ("f48", -1)])
def test_quote_missing_numeric_or_time_is_not_zero(field, value):
    raw = {"f57": "000300", "f58": "沪深300", "f170": 1, "f48": 10, "f86": 1793948400}
    raw[field] = value
    with pytest.raises(ValueError):
        parse_quote(raw)


def test_events_only_published_recent_safe_links():
    rss = """<rss><channel>
    <item><title>Policy meeting</title><link>https://www.federalreserve.gov/a</link>
    <pubDate>Wed, 28 Oct 2026 18:00:00 GMT</pubDate></item>
    <item><title>future</title><link>https://www.federalreserve.gov/b</link>
    <pubDate>Wed, 28 Oct 2027 18:00:00 GMT</pubDate></item>
    <item><title>bad</title><link>javascript:alert(1)</link>
    <pubDate>Wed, 28 Oct 2026 18:00:00 GMT</pubDate></item>
    </channel></rss>"""
    items = parse_events(rss, "美联储", now=NOW)
    assert len(items) == 1
    assert items[0]["title"] == "Policy meeting"
    assert "2026-10-29" in items[0]["published"]


def test_news_relevance_dates_strip_markup_and_dedup():
    def article(title, date="2026-11-08 10:00:00", url="https://finance.eastmoney.com/a/1.html"):
        return {"title": title, "date": date, "url": url, "content": "内容", "mediaName": "原媒体"}

    raw = {
        "result": {
            "cmsArticleWebOld": [
                article("<em>白酒</em>关税调整"),
                article("<em>白酒</em>关税调整"),
                article("毫不相关的内容", url="https://finance.eastmoney.com/a/2.html"),
                article(
                    "白酒未来报道",
                    date="2026-11-09 12:00:00",
                    url="https://finance.eastmoney.com/a/3.html",
                ),
                article("白酒", url="javascript:alert(1)"),
            ]
        }
    }
    items = parse_news(raw, ["白酒"], now=NOW)
    assert len(items) == 1
    assert items[0]["title"] == "白酒关税调整"
    assert items[0]["source"] == "原媒体（东方财富检索）"
    assert "待核实" in items[0]["implication"]


def test_trade_uses_observation_month_not_publication_time():
    rows = [
        {
            "REPORT_DATE": "2026-09-01",
            "TIME": "2026年09月份",
            "EXIT_BASE_SAME": 5.1,
            "IMPORT_BASE_SAME": -2.2,
        },
        {"REPORT_DATE": "2027-01-01", "TIME": "未来", "EXIT_BASE_SAME": 99, "IMPORT_BASE_SAME": 99},
    ]
    result = parse_trade({"result": {"data": rows}}, now=NOW)
    assert result["period"] == "2026-09"
    assert result["export_yoy"] == 5.1
    assert result["import_yoy"] == -2.2
    assert result["published"] is None
    assert "金额" in result["scope"] and "实物量" in result["scope"]


def test_sector_match_exact_industry_and_exposure_guard():
    disclosed = {
        "asof": "2026-09-30",
        "coverage": 0.4,
        "rows": [
            {"code": "600519", "name": "贵州茅台", "weight": 0.4},
        ],
    }
    stocks = {"600519": {**quote(code="600519"), "industry": "白酒Ⅱ"}}
    ctx = context_for_fund(
        "161725",
        "招商中证白酒指数A",
        True,
        holdings=disclosed,
        stocks=stocks,
        sectors=[quote(-3.2)],
        indexes=[],
        news=[],
        trade=None,
        errors=[],
        now=NOW,
    )
    assert ctx["pause_buy"]
    assert ctx["sectors"][0]["weight"] == 0.4
    assert "40.0%" in " ".join(ctx["reasons"])
    assert ctx["holdings_asof"] == "2026-09-30"


@pytest.mark.parametrize("date", ["2026-10-01 15:00", "2026-11-09 15:00"])
def test_stale_or_future_sector_cannot_trigger_numeric_action(date):
    ctx = context_for_fund(
        "161725",
        "白酒",
        True,
        holdings={
            "asof": "2026-09-30",
            "coverage": 0.5,
            "rows": [
                {"code": "600519", "name": "茅台", "weight": 0.5},
            ],
        },
        stocks={"600519": {**quote(), "industry": "白酒Ⅱ"}},
        sectors=[quote(-9, date=date)],
        indexes=[],
        news=[],
        trade=None,
        errors=[],
        now=NOW,
    )
    assert not ctx["pause_buy"]
    assert ctx["sectors"][0]["usable"] is False
    assert not ctx["buy_check_available"]


def test_old_disclosures_and_non_a_share_never_enable_sector_guard():
    kwargs = dict(
        holdings={
            "asof": "2025-09-30",
            "coverage": 0.5,
            "rows": [
                {"code": "600519", "name": "茅台", "weight": 0.5},
            ],
        },
        stocks={"600519": {**quote(), "industry": "白酒Ⅱ"}},
        sectors=[quote(-9)],
        indexes=[],
        news=[],
        trade=None,
        errors=[],
        now=NOW,
    )
    assert not context_for_fund("161725", "白酒", True, **kwargs)["pause_buy"]
    kwargs["holdings"]["asof"] = "2026-09-30"
    assert not context_for_fund("161725", "海外白酒", False, **kwargs)["pause_buy"]


def test_missing_mapping_not_invented_from_name_and_macro_not_a_buy_signal():
    ctx = context_for_fund(
        "000001",
        "某新能源基金",
        True,
        holdings=None,
        stocks={},
        sectors=[quote()],
        indexes=[],
        news=[],
        trade={"export_yoy": 50, "import_yoy": 50},
        errors=["披露取数失败"],
        now=NOW,
    )
    assert ctx["sectors"] == []
    assert not ctx["pause_buy"]
    assert not ctx["buy_check_available"]
    assert "披露取数失败" in ctx["gaps"]


def test_news_and_official_events_missing_dates_are_not_stamped_now():
    rss = (
        "<rss><channel><item><title>Missing date</title>"
        "<link>https://www.federalreserve.gov/a</link></item></channel></rss>"
    )
    assert parse_events(rss, "美联储", now=NOW) == []
    raw = {
        "result": {
            "cmsArticleWebOld": [
                {
                    "title": "白酒",
                    "date": None,
                    "url": "https://finance.eastmoney.com/a/1.html",
                }
            ]
        }
    }
    assert parse_news(raw, ["白酒"], now=NOW) == []


def test_partial_network_failures_remain_visible_and_do_not_abort(monkeypatch):
    from fund_signal import live_service as service

    def unavailable(*args, **kwargs):
        raise TimeoutError("test")

    monkeypatch.setattr(service, "fetch_sectors", unavailable)
    monkeypatch.setattr(service, "fetch_trade", unavailable)
    monkeypatch.setattr(service, "fetch_quote", unavailable)
    monkeypatch.setattr(service, "fetch_holdings", unavailable)
    monkeypatch.setattr(service, "fetch_news", unavailable)
    monkeypatch.setattr(service, "request", unavailable)
    result = service.collect_live({"000001": {"name": "测试基金", "equity": True}})
    assert not result["000001"]["pause_buy"]
    assert not result["000001"]["events"]
    assert "TimeoutError" in " ".join(result["000001"]["gaps"])
    assert result["000001"]["trade"] is None


def test_sector_pagination_does_not_drop_lower_ranked_sectors(monkeypatch):
    from types import SimpleNamespace

    from fund_signal import live_service as service

    pages = []

    def fake_request(url, params):
        page = params["pn"]
        pages.append(page)
        raw = {
            "data": {
                "total": 101,
                "diff": [
                    {
                        "f12": f"BK{page}",
                        "f14": f"行业{page}",
                        "f3": -1,
                        "f6": 100,
                        "f124": 1793948400,
                    }
                ],
            }
        }
        return SimpleNamespace(json=lambda: raw)

    monkeypatch.setattr(service, "request", fake_request)
    result = service.fetch_sectors()
    assert pages == [1, 2]
    assert len(result["rows"]) == 2
    assert result["complete"] is False
