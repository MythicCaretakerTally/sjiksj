# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""分周期固定规则与现金/份额账本。规则先固定，测试段只评价，不用来挑阈值。"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .metrics import performance_metrics


@dataclass(frozen=True)
class PeriodPolicy:
    horizon: int
    entry: float
    exit: float
    cap: float
    target_vol: float
    trend_window: int
    description: str


POLICIES = {
    5: PeriodPolicy(
        5,
        0.58,
        0.45,
        0.30,
        0.10,
        20,
        "短期：3日反转与动量加速度；20日趋势过滤，每5日评估，最多30%研究仓位",
    ),
    20: PeriodPolicy(
        20,
        0.56,
        0.44,
        0.50,
        0.12,
        60,
        "中期：60日趋势与下行风险；60日趋势过滤，每20日评估，最多50%研究仓位",
    ),
    60: PeriodPolicy(
        60,
        0.60,
        0.40,
        0.60,
        0.12,
        120,
        "长期：120/252日动量与回撤；120日趋势过滤，每60日评估，最多60%研究仓位",
    ),
}


def get_policy(horizon):
    """任意1～252日按短/中/长期套用固定研究规则，原三周期保持原值。"""
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, (int, np.integer))
        or not 1 <= horizon <= 252
    ):
        raise ValueError("预测周期需为1～252个交易日的整数。")
    if horizon in POLICIES:
        return POLICIES[horizon]
    base = POLICIES[5 if horizon <= 5 else 20 if horizon <= 20 else 60]
    return replace(
        base,
        horizon=int(horizon),
        description=f"自定义{horizon}日：沿用{base.horizon}日档的固定阈值与仓位约束，尚非该天数最优规则。",
    )


def policy_state(nav, horizon):
    p = get_policy(horizon)
    prices = nav.set_index("date").nav.sort_index()
    return pd.DataFrame(
        {
            "trend": prices / prices.rolling(p.trend_window).mean() - 1,
            "vol": prices.pct_change().rolling(20).std() * np.sqrt(244),
        }
    )


def target_weight(prob, row, policy, current_weight):
    trend, vol = float(row["trend"]), float(row["vol"])
    if not np.isfinite([prob, trend, vol]).all() or trend <= 0 or vol < 0:
        return 0.0
    if prob < policy.exit or (current_weight <= 1e-8 and prob < policy.entry):
        return 0.0
    # 进出阈值不同；等待区保持已有研究仓位，不把50%强行解释为买或卖。
    if prob < policy.entry:
        return float(
            min(current_weight, policy.cap, policy.cap * policy.target_vol / max(vol, 1e-8))
        )
    return float(min(policy.cap, policy.cap * policy.target_vol / max(vol, 1e-8)))


@dataclass
class PolicyResult:
    daily: pd.DataFrame
    strategy_metrics: dict
    benchmark_metrics: dict


def _trade(cash, shares, price, weight, fee):
    wealth, asset = cash + shares * price, shares * price
    delta = weight * wealth - asset
    amount = delta / (1 + weight * fee) if delta >= 0 else delta / (1 - weight * fee)
    cost = abs(amount) * fee
    new_shares = 0.0 if weight == 0 else shares + amount / price
    return cash - amount - cost, new_shares, abs(amount), cost


def simulate_policy(prob, nav, states, horizon, cost_bps=15.0, model_enabled=True):
    """信号T、T+1成交。仅周期边界调仓，中途份额不变；最后清仓实扣费。"""
    policy = get_policy(horizon)
    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("不支持的周期或费率。")
    prices = nav.copy()
    prices["date"] = pd.to_datetime(prices.date)
    if prices.date.duplicated().any():
        raise ValueError("净值日期不能重复。")
    prices = prices.sort_values("date").set_index("date").nav.astype(float)
    p = pd.Series(prob, dtype=float).sort_index()
    if p.empty or not p.index.is_unique or not np.isfinite(p).all() or not p.between(0, 1).all():
        raise ValueError("概率必须为非空、日期唯一的[0,1]有限数。")
    if not np.isfinite(prices).all() or not prices.gt(0).all():
        raise ValueError("净值必须为有限正数。")
    schedule, next_signal, last = {}, -1, None
    for date, probability in p.items():
        if date not in prices.index or date not in states.index:
            raise ValueError("预测日期与净值/策略特征没有对齐。")
        t = prices.index.get_loc(date)
        if t < next_signal or t + 1 + horizon >= len(prices):
            continue
        schedule[t + 1] = (date, probability)
        next_signal, last = t + horizon, t + 1 + horizon
    if not schedule:
        raise ValueError("没有完整的持有窗口。")
    first = min(schedule)
    cash, shares, previous = 1.0, 0.0, 1.0
    bcash, bshares, bprevious = 1.0, 0.0, 1.0
    fee = cost_bps / 10000
    rows = []
    for i in range(first, last + 1):
        price = float(prices.iloc[i])
        turnover = cost = 0.0
        target, signal_prob, signal_date = np.nan, np.nan, pd.NaT
        if i in schedule:
            signal_date, signal_prob = schedule[i]
            current = shares * price / (cash + shares * price)
            target = (
                target_weight(signal_prob, states.loc[signal_date], policy, current)
                if model_enabled
                else 0.0
            )
            cash, shares, turnover, cost = _trade(cash, shares, price, target, fee)
        if i == first:
            bcash, bshares, _, _ = _trade(bcash, bshares, price, 1.0, fee)
        if i == last:
            cash, shares, turnover, cost = _trade(cash, shares, price, 0.0, fee)
            bcash, bshares, _, _ = _trade(bcash, bshares, price, 0.0, fee)
            target = 0.0
        equity, bequity = cash + shares * price, bcash + bshares * price
        rows.append(
            dict(
                date=prices.index[i],
                signal_date=signal_date,
                prob=signal_prob,
                price=price,
                cash=cash,
                shares=shares,
                equity=equity,
                actual_weight=shares * price / equity,
                target=target,
                turnover=turnover,
                cost=cost,
                strategy_ret=equity / previous - 1,
                benchmark_equity=bequity,
                benchmark_ret=bequity / bprevious - 1,
            )
        )
        previous, bprevious = equity, bequity
    daily = pd.DataFrame(rows).set_index("date")
    sm = performance_metrics(daily.strategy_ret)
    bm = performance_metrics(daily.benchmark_ret)
    sm["n_trades"] = int((daily.turnover > 1e-10).sum())
    bm["n_trades"] = 2
    return PolicyResult(daily, sm, bm)


def latest_action(
    *, prob, row, horizon, current_weight, adjusted, evidence, net_edge, latest_date, now=None
):
    """诊断用于当期建议，绝不反向筛选同段历史交易。target=None不等于清仓。"""
    if not np.isfinite(current_weight) or not 0 <= current_weight <= 1:
        raise ValueError("当前仓位必须在0到100%之间。")
    policy = get_policy(horizon)
    now = pd.Timestamp.now() if now is None else pd.Timestamp(now)
    age = (now.normalize() - pd.Timestamp(latest_date).normalize()).days
    reasons = []
    if age < 0 or age > 7:
        reasons.append(f"数据日期为{pd.Timestamp(latest_date).date()}，不能作为当期操作信号。")
    if not adjusted:
        reasons.append("分红/拆分未核验，先补齐复权数据。")
    if not evidence:
        reasons.append("尚未通过相对基线优势诊断，单看上涨概率不能证明可交易。")
    if not net_edge:
        reasons.append("扣费回测尚未同时满足：收益高于扣费持有、至少10次成交、回撤不劣于持有。")
    if not np.isfinite([prob, row["trend"], row["vol"]]).all():
        reasons.append("最新概率或策略特征不完整。")
    triggers = (
        f"每{horizon}个净值交易日重新评估；空仓进入条件：上涨概率≥{policy.entry:.0%}、"
        f"趋势>0；退出条件：概率<{policy.exit:.0%}或趋势≤0。波动升高降低研究仓位。"
    )
    if reasons:
        return dict(
            action="暂不依据模型加减仓",
            target=None,
            reasons=reasons,
            triggers=triggers,
            explanation="已有持仓不等于必须清空；先按自己的资金需求和风险上限管理。",
        )
    target = target_weight(prob, row, policy, current_weight)
    difference = target - current_weight
    action = (
        "保持当前仓位，等待下次评估"
        if abs(difference) < 0.01
        else ("可考虑分批加仓" if difference > 0 else "可考虑按规则减仓")
    )
    return dict(
        action=action,
        target=target,
        reasons=["历史优势与扣费诊断通过，但不是未来收益保证。"],
        triggers=triggers,
        explanation="研究仓位按组合总资产计算；实际下单前核对申赎费用和到账时间，不自动交易。",
    )
