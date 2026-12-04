# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""公开快照的口径核验；当期风险覆盖层不改写历史预测或回测。"""

import html
import json
import math
import re
from urllib.parse import urlparse
from xml.etree import ElementTree

import pandas as pd
from lxml import html as lhtml

TZ = "Asia/Shanghai"
POLICY = {"sector_drop_pct": -2.0, "exposure_floor": 0.20, "holdings_max_days": 120}
INDEX_IDS = {"沪深300": "1.000300", "中证500": "1.000905", "创业板": "0.399006"}


def clock(now=None):
    value = pd.Timestamp.now(tz=TZ) if now is None else pd.Timestamp(now)
    return value.tz_localize(TZ) if value.tzinfo is None else value.tz_convert(TZ)


def number(value):
    out = float(value)
    if not math.isfinite(out):
        raise ValueError("源站数值不是有限数字")
    return out


def clean(value):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", "", str(value)))).strip()


def safe_url(value):
    parsed = urlparse(str(value))
    return str(value) if parsed.scheme in ("https", "http") and parsed.hostname else ""


def parse_holdings(text, *, now=None):
    match = re.search(r'\bcontent\s*:\s*("(?:[^"\\]|\\.)*")', text, re.S)
    if not match:
        raise ValueError("持仓响应缺少可识别内容，不执行远程脚本")
    root = lhtml.fromstring(json.loads(match[1]))
    choices = []
    for box in root.xpath("//div[contains(concat(' ',normalize-space(@class),' '),' boxitem ')]"):
        date = re.search(r"截止至[：:]\s*(\d{4}-\d{2}-\d{2})", box.text_content())
        tables = box.xpath(".//table")
        if date and tables and pd.Timestamp(date[1]).date() <= clock(now).date():
            choices.append((date[1], tables[0]))
    if not choices:
        raise ValueError("没有可核验的当期股票持仓表，可能为联接/债券基金或源站暂缺")
    asof, table = max(choices, key=lambda item: item[0])
    header = [re.sub(r"\s+", "", cell.text_content()) for cell in table.xpath(".//tr[th]/th")]
    try:
        columns = [header.index(label) for label in ("股票代码", "股票名称", "占净值比例")]
    except ValueError as err:
        raise ValueError("披露表列名变化，不能猜测持仓权重") from err
    rows, seen = [], set()
    for tr in table.xpath(".//tr[td]"):
        cells = tr.xpath("./td")
        if len(cells) <= max(columns):
            continue
        code, name, weight = [clean(cells[i].text_content()) for i in columns]
        if not re.fullmatch(r"\d{5,6}", code) or code in seen:
            continue
        weight = number(weight.rstrip("%")) / 100
        if not 0 <= weight <= 1:
            raise ValueError("披露持仓比例超出有效范围")
        seen.add(code)
        rows.append({"code": code, "name": name, "weight": weight})
    if not rows or sum(r["weight"] for r in rows) > 1.01:
        raise ValueError("披露持仓为空或权重不合理")
    rows = sorted(rows, key=lambda row: -row["weight"])[:10]
    return {"asof": asof, "rows": rows, "coverage": sum(r["weight"] for r in rows)}


def parse_quote(raw, *, sector=False):
    pct = number(raw.get("f3") if sector else raw.get("f170"))
    turnover = number(raw.get("f6") if sector else raw.get("f48"))
    stamp = number(raw.get("f124") if sector else raw.get("f86"))
    if turnover < 0 or stamp <= 0 or not -100 <= pct <= 100:
        raise ValueError("行情数值或时间无效")
    return {
        "code": str(raw["f12"] if sector else raw["f57"]),
        "name": str(raw["f14"] if sector else raw["f58"]),
        "pct": pct,
        "turnover": turnover,
        "quote_time": str(pd.Timestamp(stamp, unit="s", tz="UTC").tz_convert(TZ)),
        "industry": clean(raw.get("f127", "")),
        "source": "东方财富",
    }


def quote_status(quote, *, now=None):
    now, stamp = clock(now), clock(quote["quote_time"])
    if stamp > now + pd.Timedelta(minutes=1):
        return False, "源站时间超前，未用于风控"
    expected = now.normalize()
    before_open = now.hour * 60 + now.minute < 570
    if now.weekday() >= 5 or before_open:
        expected = (expected - pd.offsets.BDay(1)).normalize()
    if stamp.date() != expected.date():
        return False, "非最近预期交易日快照（节假日需核对），未用于风控"
    minute = now.hour * 60 + now.minute
    trading = now.weekday() < 5 and (570 <= minute <= 690 or 780 <= minute <= 900)
    if trading and now - stamp > pd.Timedelta(minutes=20):
        return False, "盘中行情延迟超过20分钟，未用于风控"
    return True, "盘中快照，非逐笔实时" if trading else "非交易时段，最近行情参考"


def parse_events(text, source, *, now=None):
    now, items = clock(now), []
    if len(text) > 2_000_000 or "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
        raise ValueError("公告XML包含不支持的结构")
    root = ElementTree.fromstring(text.lstrip("\ufeff"))
    for row in root.findall(".//item"):
        url, title = safe_url(row.findtext("link", "")), clean(row.findtext("title", ""))
        if not row.findtext("pubDate"):
            continue
        try:
            published = clock(row.findtext("pubDate"))
        except (TypeError, ValueError):
            continue
        if not url or not title or not pd.Timedelta(0) <= now - published <= pd.Timedelta(days=30):
            continue
        items.append(
            {
                "title": title,
                "url": url,
                "published": str(published),
                "source": source,
                "summary": clean(row.findtext("description", ""))[:400],
                "scope": "全球宏观",
                "implication": "海外利率、汇率和资金成本背景；并非该基金直接利好或利空，需阅读原文核实。",
            }
        )
    return sorted(items, key=lambda item: item["published"], reverse=True)[:5]


def parse_news(raw, keywords, *, now=None):
    now, items, seen = clock(now), [], set()
    for row in raw.get("result", {}).get("cmsArticleWebOld", []):
        title, summary = clean(row.get("title", "")), clean(row.get("content", ""))[:600]
        url = safe_url(row.get("url", ""))
        if not row.get("date"):
            continue
        try:
            published = clock(row.get("date", ""))
        except (ValueError, TypeError):
            continue
        if (
            not url
            or url in seen
            or not any(word in title + summary for word in keywords)
            or not pd.Timedelta(0) <= now - published <= pd.Timedelta(days=14)
        ):
            continue
        seen.add(url)
        mechanism = "供需、政策或盈利预期线索"
        if any(word in title + summary for word in ("关税", "制裁", "出口", "进口", "贸易")):
            mechanism = "可能影响海外订单、原料成本与供应链；具体企业敞口待核实"
        elif any(word in title + summary for word in ("利率", "降息", "加息", "汇率")):
            mechanism = "可能影响融资成本与估值；影响方向待核实"
        items.append(
            {
                "title": title,
                "summary": summary,
                "url": url,
                "published": str(published),
                "source": clean(row.get("mediaName", "未知媒体")) + "（东方财富检索）",
                "scope": "行业/持仓相关",
                "implication": mechanism + "。新闻不自动转换成买卖信号，待核实。",
            }
        )
    return sorted(items, key=lambda item: item["published"], reverse=True)[:8]


def parse_trade(raw, *, now=None):
    now = clock(now)
    rows = [
        r
        for r in raw.get("result", {}).get("data", [])
        if pd.Timestamp(r["REPORT_DATE"]).date() <= now.date()
    ]
    if not rows:
        raise ValueError("没有可用进出口统计")
    row = max(rows, key=lambda item: item["REPORT_DATE"])
    return {
        "period": str(pd.Timestamp(row["REPORT_DATE"]).to_period("M")),
        "export_yoy": number(row["EXIT_BASE_SAME"]),
        "import_yoy": number(row["IMPORT_BASE_SAME"]),
        "published": None,
        "source": "东方财富海关进出口统计",
        "url": "https://data.eastmoney.com/cjsj/hgjck.html",
        "scope": "中国全口径月度进出口金额同比（%），不是行业实物量或成交量。",
        "implication": "出口反映外需、进口反映内需与投入成本背景；不可直接推断单一行业利润。"
        "源站未提供可核验首次发布时间，不能回填历史模型。",
    }


def context_for_fund(
    code, name, equity, *, holdings, stocks, sectors, indexes, news, trade, errors, now=None
):
    now = clock(now)
    matched, reasons, gaps = [], [], list(errors)
    sector_map = {row["name"]: row for row in sectors}
    weights = {}
    asof = holdings["asof"] if holdings else None
    if holdings:
        if "联接" in name:
            gaps.append(
                "联接基金股票披露通常只覆盖少量直接持股，尚未穿透目标ETF；不能代表完整行业配置。"
            )
        for row in holdings["rows"]:
            stock = stocks.get(row["code"], {})
            industry = stock.get("industry")
            if industry in sector_map:
                weights[industry] = weights.get(industry, 0) + row["weight"]
        for industry, weight in weights.items():
            q = dict(sector_map[industry])
            q["usable"], q["status"] = quote_status(q, now=now)
            q.update(weight=weight, basis="披露重仓股所属行业精确匹配")
            matched.append(q)
        reasons.append(
            f"披露持仓截至{asof}：仅取前10只股票，覆盖当时净值的{holdings['coverage']:.1%}；"
            f"其中{sum(weights.values()):.1%}已匹配行业行情，不等于当前完整持仓或实时净值。"
        )
    else:
        gaps.append("未取得可用股票披露，未凭基金名称猜测行业权重；联接基金未穿透目标ETF。")
    linked_indexes = []
    for group, secid in INDEX_IDS.items():
        if equity and group in name:
            for item in indexes:
                if item["code"] == secid.split(".")[1]:
                    q = dict(item)
                    q["usable"], q["status"] = quote_status(q, now=now)
                    linked_indexes.append(q)
    fresh_holdings = bool(
        asof and 0 <= (now.date() - pd.Timestamp(asof).date()).days <= POLICY["holdings_max_days"]
    )
    weak_weight = sum(
        q["weight"] for q in matched if q["usable"] and q["pct"] <= POLICY["sector_drop_pct"]
    )
    weak_indexes = [q for q in linked_indexes if q["usable"] and q["pct"] <= -2]
    pause = equity and (
        (fresh_holdings and weak_weight >= POLICY["exposure_floor"]) or bool(weak_indexes)
    )
    buy_check_available = (fresh_holdings and any(q["usable"] for q in matched)) or any(
        q["usable"] for q in linked_indexes
    )
    if pause:
        reasons.append(
            f"当期风险规则：已匹配弱势行业覆盖披露净值{weak_weight:.1%}"
            f"（单行业跌幅至少2%，合计至少20%），或关联宽基指数跌幅至少2%。"
            "本批暂停模型新增申购；不因此自动清仓，不改写历史命中率。"
        )
    elif matched or linked_indexes:
        reasons.append(
            "本次关联行情未触发新增仓位拦截；这不等于支持买入，仍需通过原有历史验证与现金约束。"
        )
    else:
        gaps.append("缺少可核验关联行情，不能把未知市场背景当作利好。")
    if equity and not buy_check_available:
        reasons.append("当期关联行情或披露时效未核验，本批不新增申购；已有仓位仍按原风险约束处理。")
    if holdings and not fresh_holdings:
        gaps.append("持仓披露距今超过120天，行业权重仅作背景，不触发数值风控。")
    if holdings and sum(weights.values()) < holdings["coverage"] - 0.001:
        gaps.append("部分披露股票未匹配行情行业（含港股/北交所等）；仅列出成功部分。")
    reasons.append(
        f"事件核对：本次取得{len(news)}条已过滤发布时间的相关新闻/公告；"
        "影响途径仅为待核实解释，不根据标题情绪自动加仓或清仓。"
    )
    if trade and "period" in trade:
        reasons.append(
            f"贸易背景：{trade['period']}中国出口金额同比{trade['export_yoy']:+.1f}%、"
            f"进口金额同比{trade['import_yoy']:+.1f}%；不是该行业实物贸易量，不直接调整仓位。"
        )
    else:
        gaps.append("本次贸易统计未取得，不以零值替代。")
    gaps.extend(
        [
            "行业行情是公开快照，可能延迟；非交易时段显示最近交易日，不是基金盘中净值。",
            "新闻和宏观统计只作解释与复查清单；当期风险规则尚未证明提升收益或准确率。",
            "尚无完整行业实物贸易量、企业海外收入敞口和行业供需数据库；全球事件覆盖并非穷尽。",
        ]
    )
    return {
        "code": code,
        "captured": str(now),
        "holdings_asof": asof,
        "holdings": holdings,
        "sectors": matched,
        "indexes": linked_indexes,
        "events": news,
        "trade": trade,
        "pause_buy": bool(pause),
        "buy_check_available": bool(buy_check_available),
        "reasons": reasons,
        "gaps": list(dict.fromkeys(gaps)),
        "policy": dict(POLICY),
    }
