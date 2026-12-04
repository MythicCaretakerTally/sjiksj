# free signals: https://194-242-56-10.sslip.io/m/gh
"""逐年事前选型与滚动预测；所有训练标签按实际退出日成熟。"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import build_dataset
from .metrics import classification_metrics, performance_metrics
from .research import CANDIDATES, REFERENCE, _fit_predict, select_candidate
from .strategy import PolicyResult, _trade, get_policy, policy_state, simulate_policy


@dataclass
class AnnualResult:
    summary: dict
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    folds: pd.DataFrame = field(default_factory=pd.DataFrame)
    selection: pd.DataFrame = field(default_factory=pd.DataFrame)
    ledger: PolicyResult | None = None
    cap_ledger: PolicyResult | None = None


def _constant_allocation(daily, cap, cost_bps):
    """与策略相同日期，首日投入同仓位上限，持有份额不变，末日退出。"""
    cash, shares, previous = 1.0, 0.0, 1.0
    rows = []
    for i, (date, row) in enumerate(daily.iterrows()):
        price = float(row.price)
        turnover = cost = 0.0
        if i == 0:
            cash, shares, turnover, cost = _trade(cash, shares, price, cap, cost_bps / 10000)
        if i == len(daily) - 1:
            cash, shares, turnover, cost = _trade(cash, shares, price, 0.0, cost_bps / 10000)
        equity = cash + shares * price
        rows.append(
            dict(
                date=date,
                cash=cash,
                shares=shares,
                price=price,
                equity=equity,
                turnover=turnover,
                cost=cost,
                strategy_ret=equity / previous - 1,
            )
        )
        previous = equity
    frame = pd.DataFrame(rows).set_index("date")
    metrics = performance_metrics(frame.strategy_ret)
    metrics["n_trades"] = int((frame.turnover > 1e-10).sum())
    return PolicyResult(frame, metrics, {})


def validate_year(nav, benchmark=None, *, year, horizon=5, cost_bps=15.0, objective="brier"):
    """年初只用已成熟历史选型，年内每63个有效特征日重训，不按年末答案改规则。

    每年独立初始资金；仅评价可在该年退出的完整预测窗口。尾端不足窗口
    不强行交易，输出实际共同起止日，不能把该收益称为全年满仓收益。
    """
    policy = get_policy(horizon)
    if (
        not isinstance(year, int)
        or not 1990 <= year < pd.Timestamp.now().year
        or not np.isfinite(cost_bps)
        or not 0 <= cost_bps < 10000
    ):
        raise ValueError("请选择已结束的历史年份、支持的周期和有效费率。")
    start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
    raw = nav[["date", "nav"]].copy()
    raw["date"] = pd.to_datetime(raw.date).dt.normalize()
    raw = raw.loc[raw.date <= end].sort_values("date").reset_index(drop=True)
    if (
        raw.empty
        or raw.date.isna().any()
        or raw.date.duplicated().any()
        or not np.isfinite(raw.nav).all()
        or not raw.nav.gt(0).all()
    ):
        raise ValueError("净值需非空、日期唯一、价格正且有限。")
    summary = dict(year=year, horizon=horizon, status="insufficient", reason="")
    if (raw.date >= start).sum() < horizon + 20:
        summary["reason"] = "该年净值不足以评价完整持有窗口。"
        return AnnualResult(summary)
    bench = benchmark
    if bench is not None:
        bench = bench.copy()
        bench["date"] = pd.to_datetime(bench.date)
        bench = bench.loc[bench.date <= end]
    try:
        dataset = build_dataset(raw, bench, horizon=horizon, feature_profile="period")
        reference_columns = build_dataset(raw, bench, horizon=horizon).feature_names
    except ValueError as err:
        summary["reason"] = str(err)
        return AnnualResult(summary)
    frame = dataset.frame
    X, y = frame[dataset.feature_names], frame.label.astype(int)
    exits = pd.Series(raw.date.shift(-(horizon + 1)).array, index=pd.DatetimeIndex(raw.date))
    maturity = exits.reindex(X.index)
    initial = maturity < start
    test = (X.index >= start) & (maturity <= end)
    if initial.sum() < 500 or test.sum() < max(20, horizon):
        summary["reason"] = f"年初成熟训练{initial.sum()}条，年内完整窗口{test.sum()}条，样本不足。"
        return AnnualResult(summary)
    selected, selection = (
        select_candidate(X.loc[initial], y.loc[initial], horizon)
        if objective == "brier"
        else select_candidate(X.loc[initial], y.loc[initial], horizon, objective=objective)
    )
    dates = X.index[test]
    rows, folds = [], []
    for offset in range(0, len(dates), 63):
        current = dates[offset : offset + 63]
        known = maturity < current[0]
        part = pd.DataFrame(index=current)
        for key, candidate in (
            ("selected", selected),
            ("baseline", CANDIDATES[0]),
            ("reference", REFERENCE),
        ):
            columns = reference_columns if key == "reference" else dataset.feature_names
            probabilities, _ = _fit_predict(
                X.loc[known, columns],
                y.loc[known],
                X.loc[current, columns],
                candidate,
                horizon,
            )
            part[key] = probabilities
        part["actual"] = y.loc[current]
        part["exit_date"] = maturity.loc[current]
        rows.append(part)
        folds.append(
            dict(
                train_until=str(X.index[known][-1].date()),
                label_until=str(maturity.loc[known].max().date()),
                test_start=str(current[0].date()),
                test_end=str(current[-1].date()),
                n_train=int(known.sum()),
                n_test=len(current),
            )
        )
    predictions = pd.concat(rows)
    ledger = simulate_policy(
        predictions.selected,
        raw.loc[raw.date >= start],
        policy_state(raw, horizon),
        horizon,
        cost_bps=cost_bps,
        model_enabled=selected.model_type != "prior",
    )
    cap = _constant_allocation(ledger.daily, policy.cap, cost_bps)
    sm, bm = ledger.strategy_metrics, ledger.benchmark_metrics
    summary.update(
        status="ok" if raw.date.max() >= end - pd.Timedelta(days=7) else "partial",
        reason="",
        model=selected.key,
        selection_train_until=str(X.index[initial][-1].date()),
        selection_label_until=str(maturity.loc[initial].max().date()),
        samples=len(predictions),
        nonoverlap_samples=len(predictions.iloc[::horizon]),
        start=str(ledger.daily.index.min().date()),
        end=str(ledger.daily.index.max().date()),
        strategy_return=sm["total_return"],
        strategy_drawdown=sm["max_drawdown"],
        full_hold_return=bm["total_return"],
        full_hold_drawdown=bm["max_drawdown"],
        cap_hold_return=cap.strategy_metrics["total_return"],
        cap_hold_drawdown=cap.strategy_metrics["max_drawdown"],
        trades=sm["n_trades"],
        cost_bps=cost_bps,
        objective=objective,
    )
    for key in ("selected", "baseline", "reference"):
        scores = classification_metrics(predictions.actual, predictions[key])
        summary[f"{key}_accuracy"] = scores["accuracy"]
        summary[f"{key}_brier"] = scores["brier"]
    return AnnualResult(summary, predictions, pd.DataFrame(folds), selection, ledger, cap)
