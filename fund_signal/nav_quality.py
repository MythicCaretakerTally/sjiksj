# free signals: https://194-242-56-10.sslip.io/m/gh
"""研究专用净值审计；原数据接口保持不变。不把累计净值冒充复权净值。"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PreparedNav:
    nav: pd.DataFrame
    raw: pd.DataFrame
    adjusted: bool
    notes: list[str]


def prepare_nav(frame: pd.DataFrame) -> PreparedNav:
    if not {"date", "nav"}.issubset(frame):
        raise ValueError("需要 date、nav 两列。")
    raw = frame.copy()
    raw["date"] = pd.to_datetime(raw.date, errors="raise").dt.normalize()
    raw["nav"] = pd.to_numeric(raw.nav, errors="raise")
    if raw.empty or raw.date.isna().any() or raw.date.duplicated().any():
        raise ValueError("日期不能为空或重复（同一自然日也不能重复）。")
    if raw.date.max() > pd.Timestamp.now().normalize():
        raise ValueError("净值包含未来日期。")
    if not np.isfinite(raw.nav).all() or not raw.nav.gt(0).all():
        raise ValueError("净值必须为有限正数。")
    raw = raw.sort_values("date").reset_index(drop=True)
    out = raw[["date", "nav"]].copy()
    notes = []
    events = {"cash_dividend", "split_ratio"} & set(raw)
    if "adjusted_nav" in raw:
        if events:
            raise ValueError("复权净值和事件列只能选择一种，避免重复调整。")
        adjusted = pd.to_numeric(raw.adjusted_nav, errors="raise")
        if not np.isfinite(adjusted).all() or not adjusted.gt(0).all():
            raise ValueError("adjusted_nav 必须全部为有限正数。")
        out["nav"] = adjusted
        notes.append("使用上传者声明的分红再投资复权净值；本程序未独立核验来源。")
        known = True
    elif events:
        if events != {"cash_dividend", "split_ratio"}:
            raise ValueError("事件模式需要同时提供 cash_dividend 和 split_ratio，普通日填 0 和 1。")
        cash = pd.to_numeric(raw.cash_dividend, errors="raise")
        split = pd.to_numeric(raw.split_ratio, errors="raise")
        if (
            not np.isfinite(cash).all()
            or not np.isfinite(split).all()
            or (cash < 0).any()
            or (split <= 0).any()
        ):
            raise ValueError("每旧份现金分红必须非负，拆分新份/旧份比例必须为正且有限。")
        if ((cash != 0) & (split != 1)).any():
            raise ValueError("同日分红和拆分口径不明确，请直接提供复权净值。")
        if cash.iloc[0] != 0 or split.iloc[0] != 1:
            raise ValueError("首日事件缺少前一日净值，无法核算。")
        gross = (raw.nav * split + cash) / raw.nav.shift(1)
        gross.iloc[0] = 1.0
        out["nav"] = raw.nav.iloc[0] * gross.cumprod()
        notes.append("按上传者声明的完整事件表向前累计分红再投资收益；事件日期须为除息/折算日。")
        known = True
    else:
        known = False
        notes.append(
            "未复权：缺少完整分红/拆分资料，净值跳变可能是分红而非亏损；禁止据此给实时仓位。"
        )
    jumps = int((raw.nav.pct_change().abs() > 0.10).sum())
    if jumps:
        notes.append(
            f"发现 {jumps} 次单日绝对变动超过10%，请核对分红、拆分或数据错误；未自动删除。"
        )
    notes.append(f"原始 {len(raw)} 条记录全部保留；没有插值、后值填充或静默删除。")
    return PreparedNav(out, raw, known, notes)
