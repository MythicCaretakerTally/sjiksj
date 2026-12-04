# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""按最近披露比例折算组合行业分布，不将其当作当前穿透持仓。"""

import math

import pandas as pd

from .live_context import POLICY, clock


def sector_exposure(positions, total, contexts, *, now=None):
    today = clock(now).date()
    buckets, excluded = {}, []
    for code, amount in positions.items():
        if amount <= 0:
            continue
        context = contexts.get(code) or {}
        try:
            asof = pd.Timestamp(context["holdings_asof"]).date()
            if not 0 <= (today - asof).days <= POLICY["holdings_max_days"]:
                raise ValueError("披露日期过期")
            sectors = context.get("sectors", [])
            weights = [float(row["weight"]) for row in sectors]
            if (
                not sectors
                or any(not math.isfinite(w) or not 0 <= w <= 1 for w in weights)
                or math.fsum(weights) > 1
                or len({row["name"] for row in sectors}) != len(sectors)
            ):
                raise ValueError("行业权重不可用")
        except (KeyError, ValueError, TypeError):
            excluded.append(code)
            continue
        for sector, weight in zip(sectors, weights, strict=True):
            if weight == 0:
                continue
            bucket = buckets.setdefault(sector["name"], {"amount": 0.0, "funds": []})
            bucket["amount"] += amount * weight
            bucket["funds"].append(f"{code}（披露{asof}，基金内占{weight:.1%}）")
    rows = [
        {
            "行业": name,
            "按披露折算金额（元）": bucket["amount"],
            "占输入总资产": bucket["amount"] / total,
            "涉及基金数": len(bucket["funds"]),
            "来源及披露日期": "；".join(bucket["funds"]),
        }
        for name, bucket in buckets.items()
    ]
    rows.sort(key=lambda row: (-row["按披露折算金额（元）"], row["行业"]))
    matched = math.fsum(row["按披露折算金额（元）"] for row in rows)
    return {
        "rows": rows,
        "matched": matched,
        "unmapped": max(0.0, math.fsum(positions.values()) - matched),
        "excluded": excluded,
        "note": "按输入市值乘以最近120天内披露的重仓股行业比例折算；不同基金披露日可能不同，"
        "不等于当前实际行业仓位。未匹配部分含未披露持仓、非股票资产和未穿透ETF，"
        "不能当成低风险或现金；未据此自动调整交易金额。",
    }
