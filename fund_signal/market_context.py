# free signals: https://194-242-56-10.sslip.io/m/gh
"""多指数环境解释；不是经过收益验证的独立交易模型。"""

import numpy as np
import pandas as pd


def market_context(histories, *, asof, now=None):
    asof = pd.Timestamp(asof).normalize()
    today = pd.Timestamp.now().normalize() if now is None else pd.Timestamp(now).normalize()
    cutoff = min(asof, today)
    rows, warnings = [], []
    for name, history in histories.items():
        try:
            frame = history[["date", "close"]].copy()
            frame["date"] = pd.to_datetime(frame.date).dt.normalize()
            frame = frame.loc[frame.date <= cutoff].sort_values("date")
            close = pd.to_numeric(frame.close, errors="raise")
            if (
                len(frame) < 120
                or frame.date.duplicated().any()
                or frame.date.isna().any()
                or not np.isfinite(close).all()
                or not close.gt(0).all()
            ):
                raise ValueError("历史不足120日或存在无效/重复数据")
            date = frame.date.iloc[-1]
            if (asof - date).days > 7 or (today - date).days > 7 or asof > today:
                raise ValueError(f"截至{date.date()}，不适合作当期环境判断")
            ret20 = float(close.iloc[-1] / close.iloc[-21] - 1)
            gap60 = float(close.iloc[-1] / close.tail(60).mean() - 1)
            rows.append(
                {
                    "指数": name,
                    "数据日期": str(date.date()),
                    "近20日涨跌": ret20,
                    "偏离60日均线": gap60,
                    "20日年化波动": float(close.pct_change().tail(20).std() * np.sqrt(244)),
                    "状态": "偏弱"
                    if ret20 < 0 and gap60 <= 0
                    else ("偏强" if ret20 > 0 and gap60 > 0 else "分化"),
                }
            )
        except (KeyError, TypeError, ValueError, IndexError) as err:
            warnings.append(f"{name}：{err}；未填充或替换数据。")
    weak = sum(r["状态"] == "偏弱" for r in rows)
    strong = sum(r["状态"] == "偏强" for r in rows)
    status = (
        "unavailable"
        if len(rows) < 2
        else "risk"
        if weak >= 2
        else "supportive"
        if strong >= 2
        else "mixed"
    )
    labels = {
        "unavailable": "市场数据不足，暂不形成综合判断",
        "risk": "多个指数趋势偏弱，新增仓位需谨慎",
        "supportive": "多个指数趋势偏强，继续核对基金自身条件",
        "mixed": "指数表现分化，暂不形成一致方向",
    }
    return {
        "status": status,
        "label": labels[status],
        "valid": len(rows),
        "rows": rows,
        "warnings": warnings,
        "asof": str(cutoff.date()),
        "explanation": (
            "依据近20日涨跌与60日均线的固定解释规则，不代表未来涨跌或收益保证。"
            "这里只覆盖所列指数，不等于全A股广度；不修改模型概率或历史回测。"
        ),
    }
