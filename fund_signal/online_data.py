# free signals: https://194-242-56-10.sslip.io/m/gh
"""研究页的有界联网接口；事件不完整时保留原净值并明确降级。"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import numpy as np
import pandas as pd
import requests

from .nav_quality import prepare_nav

INDEXES = {"沪深300": "sh000300", "中证500": "sh000905", "创业板指": "sz399006"}


def _get_text(url):
    response = requests.get(url, timeout=(5, 15), headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    return response.text


def parse_nav_script(text):
    match = re.search(r"var\s+Data_netWorthTrend\s*=\s*(\[.*?\])\s*;", text, re.S)
    if not match:
        raise ValueError("源站未返回可识别的单位净值，不执行网页脚本。")
    try:
        rows = pd.DataFrame(json.loads(match[1]))
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(rows["x"], unit="ms", utc=True)
                .dt.tz_convert("Asia/Shanghai")
                .dt.tz_localize(None)
                .dt.normalize(),
                "nav": pd.to_numeric(rows["y"], errors="raise"),
                "event_hint": rows["unitMoney"].fillna("").astype(str),
            }
        )
        prepare_nav(out)
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError(f"单位净值格式不完整：{err}") from err
    return out.sort_values("date").reset_index(drop=True)


def _event_table(tables, date_column, empty_marker):
    matches = [t for t in tables if date_column in t.columns]
    if len(matches) != 1:
        raise ValueError(f"未能唯一识别{date_column}表，不能把缺失表当作没有事件。")
    table = matches[0].copy()
    if table.empty:
        raise ValueError(f"{date_column}表为空，未明确声明无事件。")
    if len(table) == 1 and empty_marker in str(table.iloc[0][date_column]):
        return None
    table[date_column] = pd.to_datetime(table[date_column], errors="raise").dt.normalize()
    if table[date_column].isna().any() or table[date_column].duplicated().any():
        raise ValueError(f"{date_column}缺失或重复，需人工核对。")
    return table


def attach_events(raw, tables):
    out = raw.copy()
    out["cash_dividend"], out["split_ratio"] = 0.0, 1.0
    dividends = _event_table(tables, "除息日", "暂无分红")
    splits = _event_table(tables, "拆分折算日", "暂无拆分")
    event_dates = set()
    first, last = out.date.min(), out.date.max()
    if dividends is not None:
        columns = [c for c in dividends if "分红" in str(c) and "发放" not in str(c)]
        if len(columns) != 1:
            raise ValueError("现金分红列口径不明。")
        for _, event in dividends.iterrows():
            date = event["除息日"]
            if date < first or date > last:
                continue
            text = re.sub(r"\s+", "", str(event[columns[0]]))
            match = re.fullmatch(r"每(?:(\d+(?:\.\d+)?)?)份派现金(\d+(?:\.\d+)?)元", text)
            if not match:
                raise ValueError(f"无法核验现金分红口径：{text}")
            units = float(match[1] or 1)
            if units <= 0:
                raise ValueError("分红份额基数必须为正。")
            value = float(match[2]) / units
            if date not in set(out.date):
                raise ValueError(f"除息日{date.date()}缺少净值，不能移动事件日期。")
            out.loc[out.date == date, "cash_dividend"] = value
            event_dates.add(date)
    if splits is not None:
        if "拆分折算比例" not in splits:
            raise ValueError("缺少拆分比例。")
        for _, event in splits.iterrows():
            date = event["拆分折算日"]
            if date < first or date > last:
                continue
            text = re.sub(r"\s+", "", str(event["拆分折算比例"]))
            match = re.fullmatch(r"1[:：](\d+(?:\.\d+)?)", text)
            if not match or float(match[1]) <= 0:
                raise ValueError(f"无法核验拆分新份/旧份口径：{text}")
            if date not in set(out.date):
                raise ValueError(f"拆分日{date.date()}缺少净值。")
            out.loc[out.date == date, "split_ratio"] = float(match[1])
            event_dates.add(date)
    hinted = set(out.loc[out.event_hint.astype(str).str.strip().ne(""), "date"])
    if not hinted.issubset(event_dates):
        raise ValueError("净值走势标注的事件未全部出现在事件表，不能宣称事件核验完整。")
    prepare_nav(out)
    return out


def fetch_prepared_nav(code):
    if not isinstance(code, str) or not re.fullmatch(r"\d{6}", code):
        raise ValueError("基金代码必须为6位数字。")
    url = f"https://fund.eastmoney.com/pingzhongdata/{code}.js"
    raw = parse_nav_script(_get_text(url))
    try:
        html = _get_text(f"https://fundf10.eastmoney.com/fhsp_{code}.html")
        result = prepare_nav(attach_events(raw, pd.read_html(StringIO(html))))
        result.notes = [
            "来源：东方财富单位净值及分红/拆分表，已核对事件日期与每份口径并前向复权；"
            "这是同一源站的交叉核验，不是独立数据认证。",
            *[n for n in result.notes if "上传者" not in n],
        ]
    except Exception as err:
        result = prepare_nav(raw)
        result.notes.insert(0, f"联网事件核验未完成，保留真实单位净值且不标为复权：{err}")
    result.notes.append(f"联网获取时间：{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}；来源：{url}")
    return result


def fetch_index_history(symbol):
    """沿用AkShare文档的东方财富日线字段，补显式网络超时。"""
    if symbol not in INDEXES.values():
        raise ValueError("仅支持已登记的A股指数。")
    market = "1" if symbol.startswith("sh") else "0"
    params = {
        "secid": f"{market}.{symbol[2:]}",
        "fields1": "f1,f2,f3,f4,f5",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
        "klt": "101",
        "fqt": "0",
        "beg": "19900101",
        "end": pd.Timestamp.now().strftime("%Y%m%d"),
    }
    response = requests.get(
        "https://push2his.eastmoney.com/api/qt/stock/kline/get",
        params=params,
        timeout=(5, 15),
    )
    response.raise_for_status()
    data = response.json().get("data") or {}
    rows = data.get("klines") or []
    if not rows:
        raise ValueError(f"{symbol}未返回指数历史。")
    fields = [row.split(",") for row in rows]
    out = pd.DataFrame(
        {
            "date": pd.to_datetime([f[0] for f in fields], errors="raise"),
            "close": pd.to_numeric([f[2] for f in fields], errors="raise"),
        }
    )
    if (
        out.date.duplicated().any()
        or out.date.isna().any()
        or not np.isfinite(out.close).all()
        or not out.close.gt(0).all()
    ):
        raise ValueError(f"{symbol}指数日期或价格无效。")
    return out.sort_values("date").reset_index(drop=True)


def fetch_market_history():
    frames, warnings = {}, []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {name: pool.submit(fetch_index_history, symbol) for name, symbol in INDEXES.items()}
        for name, job in jobs.items():
            try:
                frames[name] = job.result()
            except Exception as err:
                warnings.append(f"{name}获取失败：{err}")
    return frames, warnings
