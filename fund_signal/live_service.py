# free signals: https://194-242-56-10.sslip.io/m/gh
"""有界联网、部分失败可见；仅发送基金/证券代码，不发送持仓金额。"""

import json
import re
from concurrent.futures import ThreadPoolExecutor

import requests

from .live_context import (
    INDEX_IDS,
    clock,
    context_for_fund,
    parse_events,
    parse_holdings,
    parse_news,
    parse_quote,
    parse_trade,
)

HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://fund.eastmoney.com/"}
FEEDS = {
    "美联储官方公告": "https://www.federalreserve.gov/feeds/press_monetary.xml",
    "欧洲央行官方公告": "https://www.ecb.europa.eu/rss/press.html",
}


def request(url, params=None):
    response = requests.get(url, params=params, headers=HEADERS, timeout=(4, 10))
    response.raise_for_status()
    response.encoding = "utf-8-sig"
    if len(response.content) > 3_000_000:
        raise ValueError("数据响应超出本次读取上限")
    return response


def batch(jobs, workers=4):
    """每个失败都保留；不把异常结果伪装成空数据成功。"""

    def call(item):
        key, function = item
        try:
            return key, function(), None
        except Exception as err:
            # 公开接口异常不回显潜在请求头或个人数据。
            return key, None, f"{key}：{type(err).__name__}，本次未取得"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(call, jobs.items()))
    return ({k: v for k, v, e in results if e is None}, [e for k, v, e in results if e])


def fetch_quote(secid):
    raw = request(
        "https://push2.eastmoney.com/api/qt/stock/get",
        {
            "secid": secid,
            "fields": "f57,f58,f43,f170,f48,f86,f127",
            "fltt": 2,
        },
    ).json()
    return parse_quote(raw.get("data") or {})


def fetch_sectors():
    rows, total = {}, None
    for page in range(1, 7):
        raw = (
            request(
                "https://push2.eastmoney.com/api/qt/clist/get",
                {
                    "pn": page,
                    "pz": 100,
                    "np": 1,
                    "fltt": 2,
                    "fid": "f12",
                    "po": 0,
                    "fs": "m:90 t:2 f:!50",
                    "fields": "f12,f14,f3,f6,f124",
                },
            )
            .json()
            .get("data")
            or {}
        )
        total = int(raw.get("total", 0))
        for item in raw.get("diff", []):
            try:
                parsed = parse_quote(item, sector=True)
            except (KeyError, TypeError, ValueError):
                continue
            rows[parsed["code"]] = parsed
        if page * 100 >= total:
            break
    if not rows:
        raise ValueError("行业行情为空")
    return {"rows": list(rows.values()), "complete": len(rows) >= total, "total": total}


def fetch_holdings(code):
    for year in (clock().year, clock().year - 1):
        try:
            text = request(
                "https://fundf10.eastmoney.com/FundArchivesDatas.aspx",
                {
                    "type": "jjcc",
                    "code": code,
                    "topline": 10,
                    "year": year,
                    "month": "",
                },
            ).text
            return parse_holdings(text)
        except (ValueError, requests.HTTPError):
            if year == clock().year - 1:
                raise
    raise ValueError("无股票披露")


def fetch_trade():
    raw = request(
        "https://datacenter-web.eastmoney.com/api/data/v1/get",
        {
            "reportName": "RPT_ECONOMY_CUSTOMS",
            "columns": "REPORT_DATE,TIME,EXIT_BASE_SAME,IMPORT_BASE_SAME",
            "pageNumber": 1,
            "pageSize": 6,
            "sortColumns": "REPORT_DATE",
            "sortTypes": -1,
            "source": "WEB",
            "client": "WEB",
        },
    ).json()
    return parse_trade(raw)


def fetch_news(keyword):
    param = {
        "uid": "",
        "keyword": keyword,
        "type": ["cmsArticleWebOld"],
        "client": "web",
        "clientType": "web",
        "clientVersion": "1",
        "param": {
            "cmsArticleWebOld": {
                "searchScope": "default",
                "sort": "time",
                "pageIndex": 1,
                "pageSize": 10,
            }
        },
    }
    raw = request(
        "https://search-api-web.eastmoney.com/search/jsonp",
        {
            "cb": "",
            "param": json.dumps(param, ensure_ascii=False),
        },
    ).json()
    if raw.get("code") != 0:
        raise ValueError("新闻接口未成功")
    return parse_news(raw, [keyword])


def collect_live(profiles):
    """输入仅代码与公开名称/类型；一次共享全市场背景，避免每只重复拉取。"""
    if len(profiles) > 8 or any(not re.fullmatch(r"[0-9]{6}", c) for c in profiles):
        raise ValueError("实时分析最多8个合法基金代码")
    jobs = {"行业行情": fetch_sectors, "贸易统计": fetch_trade}
    for group, secid in INDEX_IDS.items():
        jobs[group] = lambda secid=secid: fetch_quote(secid)
    for source, url in FEEDS.items():
        jobs[source] = lambda source=source, url=url: parse_events(request(url).text, source)
    shared, common_errors = batch(jobs)
    disclosures, disclosure_errors = batch({c: lambda c=c: fetch_holdings(c) for c in profiles})
    stock_codes = sorted(
        {
            r["code"]
            for h in disclosures.values()
            for r in h["rows"]
            if re.fullmatch(r"(?:60|68|00|30)\d{4}", r["code"])
        }
    )
    stocks, stock_errors = batch(
        {c: lambda c=c: fetch_quote(("1." if c.startswith("6") else "0.") + c) for c in stock_codes}
    )
    keywords_by_code = {}
    for code, profile in profiles.items():
        h = disclosures.get(code, {})
        industries = list(
            dict.fromkeys(stocks.get(r["code"], {}).get("industry", "") for r in h.get("rows", []))
        )
        keywords = [re.sub(r"[ⅠⅡⅢⅣIV]+$", "", word) for word in industries if word][:2]
        if not keywords:
            keywords = [g for g in INDEX_IDS if g in profile["name"]][:1]
        if not keywords and h.get("rows"):
            keywords = [h["rows"][0]["name"]]
        keywords_by_code[code] = keywords
    keywords = list(dict.fromkeys(k for values in keywords_by_code.values() for k in values))
    news, news_errors = batch({k: lambda k=k: fetch_news(k) for k in keywords})
    sector_data = shared.get("行业行情", {"rows": [], "complete": False})
    if not sector_data["complete"]:
        common_errors.append("行业行情列表不完整，未取得的行业不以零涨跌替代。")
    indexes = [shared[g] for g in INDEX_IDS if g in shared]
    events = [e for source in FEEDS for e in shared.get(source, [])]
    result = {}
    for code, profile in profiles.items():
        related = [event for key in keywords_by_code[code] for event in news.get(key, [])]
        related = list({e["url"]: e for e in related}.values())
        relevant_stocks = {r["code"] for r in disclosures.get(code, {}).get("rows", [])}
        errors = common_errors + [e for e in disclosure_errors if e.startswith(code + "：")]
        errors += [e for e in stock_errors if e.split("：")[0] in relevant_stocks]
        errors += [e for e in news_errors if e.split("：")[0] in keywords_by_code[code]]
        if not related:
            errors.append("未取得足够匹配的近期行业新闻；没有新闻不等于没有风险事件。")
        result[code] = context_for_fund(
            code,
            profile["name"],
            profile["equity"],
            holdings=disclosures.get(code),
            stocks=stocks,
            sectors=sector_data["rows"],
            indexes=indexes,
            news=related[:8] + events,
            trade=shared.get("贸易统计"),
            errors=errors,
        )
    return result
