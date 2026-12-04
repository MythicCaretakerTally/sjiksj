# free signals: https://194-242-56-10.sslip.io/m/gh
"""限定候选范围并逐只执行现有研究；用户持仓不进入公开数据缓存。"""

import json
import re

from .online_data import _get_text
from .portfolio import INDEX_GROUPS, MAX_FUNDS

CATALOGUE_URL = "https://fund.eastmoney.com/js/fundcode_search.js"


def discover_candidates():
    """代码顺序仅保证可复现，不以历史收益选赢家。"""
    text = _get_text(CATALOGUE_URL)
    match = re.search(r"var\s+r\s*=\s*(\[.*\])\s*;", text, re.S)
    if not match:
        raise ValueError("基金目录格式变更，暂不自动添加候选。")
    rows = json.loads(match[1])
    candidates = []
    for group in INDEX_GROUPS:
        matches = [
            row
            for row in rows
            if len(row) >= 4
            and re.fullmatch(r"[0-9]{6}", str(row[0]))
            and group in str(row[2])
            and "联接" in str(row[2])
            and str(row[2]).endswith("A")
            and "增强" not in str(row[2])
            and "股票" in str(row[3])
            and not any(
                word in str(row[2]) + str(row[3]) for word in ("QDII", "港股", "海外", "全球")
            )
        ]
        if matches:
            chosen = min(matches, key=lambda row: str(row[0]))
            candidates.append({"code": str(chosen[0]), "name": str(chosen[2]), "group": group})
    if not candidates:
        raise ValueError("目录没有匹配的普通A类宽基联接基金，未自动添加候选。")
    return candidates


def collect_reports(positions, watchlist, horizon, *, auto, analyze, progress=None):
    codes = list(dict.fromkeys([*positions, *watchlist]))
    if len(codes) > MAX_FUNDS:
        raise ValueError(f"持仓与观察名单合计最多{MAX_FUNDS}只不同基金。")
    warnings, catalogue = [], []
    if auto:
        try:
            catalogue = discover_candidates()
            for candidate in catalogue:
                if candidate["code"] not in codes and len(codes) < MAX_FUNDS:
                    codes.append(candidate["code"])
        except Exception as err:
            warnings.append(f"自动候选读取失败：{err}；仍继续分析已填写基金。")
    reports, errors = {}, {}
    for index, code in enumerate(codes):
        if progress:
            progress(index, len(codes), code)
        try:
            reports[code] = analyze(code, horizon)
        except Exception as err:
            errors[code] = str(err)
    if progress:
        progress(len(codes), len(codes), "")
    return reports, errors, warnings, [c for c in catalogue if c["code"] in codes]
