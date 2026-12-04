# free signals: https://194-242-56-10.sslip.io/m/gh
"""把已有研究结论转换成可读计划，不改变模型、概率或回测规则。"""

import numpy as np
import pandas as pd

from .strategy import get_policy, latest_action, policy_state


def build_plan(
    *,
    nav,
    prob,
    horizon,
    current_weight,
    capital,
    limit,
    max_step,
    adjusted,
    evidence,
    net_edge,
    latest_date,
    now=None,
    market=None,
    equity_fund=False,
):
    values = [prob, current_weight, capital, limit, max_step]
    if (
        not np.isfinite(values).all()
        or not 0 <= prob <= 1
        or not 0 <= current_weight <= 1
        or capital <= 0
        or not 0 <= limit <= 1
        or not 0 < max_step <= 1
    ):
        raise ValueError("概率、仓位、金额或单次调整上限无效。")
    date = pd.Timestamp(latest_date).normalize()
    today = pd.Timestamp.now().normalize() if now is None else pd.Timestamp(now).normalize()
    frame = nav[["date", "nav"]].copy()
    frame["date"] = pd.to_datetime(frame.date).dt.normalize()
    frame = frame.loc[frame.date <= date].sort_values("date")
    if (
        frame.empty
        or frame.date.duplicated().any()
        or frame.date.iloc[-1] != date
        or not np.isfinite(frame.nav).all()
        or not frame.nav.gt(0).all()
    ):
        raise ValueError("净值日期须唯一、包含分析日，净值须为有限正数。")
    policy = get_policy(horizon)
    prices = frame.nav
    ma = float(prices.tail(policy.trend_window).mean())
    ready = len(frame) >= max(policy.trend_window, 21)
    row = policy_state(frame, horizon).iloc[-1]
    result = latest_action(
        prob=prob,
        row=row,
        horizon=horizon,
        current_weight=current_weight,
        adjusted=adjusted,
        evidence=evidence,
        net_edge=net_edge,
        latest_date=date,
        now=today,
    )
    trend = float(row["trend"])
    vol = float(row["vol"])
    market_description = (
        f"截至{date.date()}，分析净值{prices.iloc[-1]:.4f}，"
        f"{policy.trend_window}日均线{ma:.4f}；"
        f"相对均线{trend:+.1%}，近20日年化波动{vol:.1%}。"
        if ready
        else f"截至{date.date()}，历史长度不足，暂不形成完整趋势判断。"
    )
    direction = "方向不清" if 0.45 <= prob <= 0.55 else ("偏涨" if prob > 0.55 else "偏跌")
    target = result["target"] if ready else None
    basis = "通过历史诊断的模型规则，受用户仓位上限约束"
    headline = result["action"]
    why = list(result["reasons"])
    age = (today - date).days
    excess = max(0.0, current_weight - limit) * capital
    if age < 0:
        headline, target = "先核对数据日期，暂不操作", None
    elif age > 7:
        headline, target = "先更新净值，再判断加减仓", None
    elif current_weight > limit:
        headline, target = "已超仓，按自设上限分批降低敞口", limit
        basis = "用户自设仓位上限，不是模型预测"
        why.insert(0, f"当前{current_weight:.0%}，高于你设定的{limit:.0%}上限。")
    elif target is None:
        headline = "已有仓位先观察，暂不追加" if current_weight > 0 else "保持观望，等待入场条件"
    else:
        target = min(target, limit)
        difference = target - current_weight
        if abs(difference) < 0.01:
            headline, target = "持有观察，暂不调整", current_weight
        else:
            headline = "满足研究条件，可分批加仓" if difference > 0 else "按研究规则分批减仓"
    market_note = "尚未提供可核对的A股市场环境。"
    if market is not None:
        market_note = market["label"]
    if equity_fund:
        market_date = pd.Timestamp(market["asof"]) if market else pd.NaT
        known = (
            market is not None
            and market["status"] != "unavailable"
            and pd.notna(market_date)
            and 0 <= (date - market_date).days <= 7
        )
        why.append(f"A股环境检查：{market_note}；只限制新增仓位，不因此要求卖光。")
        if target is not None and target > current_weight:
            if not known:
                headline, target = "先核对A股市场数据，暂不追加", None
            elif market["status"] == "risk":
                headline, target = "A股环境偏弱，暂停追加并观察", current_weight
    next_weight, amount = None, None
    if target is not None:
        next_weight = float(current_weight + np.clip(target - current_weight, -max_step, max_step))
        amount = float((next_weight - current_weight) * capital)
    if age < 0 or age > 7:
        instruction = "先取得并核对最新已公布净值，再运行分析；历史计划只供复盘。"
    elif amount is None:
        instruction = (
            "本次不追加；已有仓位按资金使用期限和自设上限管理，下次净值更新后再评估。"
            if current_weight > 0
            else "本次不新开仓，等待数据、验证和入场条件同时满足。"
        )
    elif abs(amount) < 0.01:
        instruction = "保持当前仓位，等下一个已公布净值更新后复查。"
    else:
        verb = "增加" if amount > 0 else "减少"
        instruction = (
            f"首笔计划{verb}约{abs(amount):,.0f}元，将仓位从{current_weight:.1%}调到"
            f"{next_weight:.1%}；不在同一天连续补齐剩余差额，下次复查后决定下一笔。"
        )
    return dict(
        headline=headline,
        direction=direction,
        today=instruction,
        why=why,
        market=market_description,
        market_context=market_note,
        equity_fund=equity_fund,
        position=dict(target=target, next_weight=next_weight, amount=amount, basis=basis),
        risk_excess_amount=excess,
        entry_condition=(
            f"先通过数据与历史优势检查；上涨概率达到{policy.entry:.0%}，"
            f"分析净值站上{policy.trend_window}日均线，且未超过自设仓位上限，才评估加仓。"
            + ("A股偏股基金还须市场数据可用且未呈现多个指数一致偏弱。" if equity_fund else "")
        ),
        exit_condition=(
            f"已通过验证的模型方案：概率低于{policy.exit:.0%}或跌至"
            f"{policy.trend_window}日均线及以下，重新计算减仓计划；"
            "未通过验证时，不凭这一条自动卖出。超过自设仓位上限则独立处理。"
        ),
        invalidates=(
            "数据过期、分红或拆分未核验、趋势反转或验证优势消失时，停止沿用模型计划。"
            "均线和阈值是研究规则，不保证收益，也不是止损成交价。"
        ),
        review=(
            f"每次净值更新后检查条件；模型回测按{horizon}个净值交易日评估调仓。"
            "交易使用提交后实际确认净值，金额为费用前估算；先核对短赎费和到账时间。"
        ),
    )


def plan_markdown(name, plan):
    """页面与下载使用同一份计划，避免结论不一致。"""
    lines = [
        f"## {name}：{plan['headline']}",
        "",
        f"现在：{plan['today']}",
        f"方向：{plan['direction']}",
        f"趋势依据：{plan['market']}",
        f"A股市场环境：{plan['market_context']}",
        "",
        "判断理由：",
        *[f"- {reason}" for reason in plan["why"]],
        "",
        f"加仓条件：{plan['entry_condition']}",
        f"减仓条件：{plan['exit_condition']}",
        f"失效条件：{plan['invalidates']}",
        f"复查安排：{plan['review']}",
    ]
    position = plan["position"]
    if position["target"] is not None:
        lines.extend(
            [
                f"仓位依据：{position['basis']}",
                f"最终目标仓位：{position['target']:.1%}；首笔后仓位：{position['next_weight']:.1%}",
            ]
        )
    return "\n\n".join(lines)
