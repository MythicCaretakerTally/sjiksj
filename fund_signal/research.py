# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""开发段选择、末段留出验证、分周期策略；不从留出段反选模型或阈值。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import backtest as bt
from . import features as ft
from . import model as md
from .metrics import classification_metrics


@dataclass(frozen=True)
class Candidate:
    key: str
    name: str
    model_type: str
    window: int | None = None
    calibration: str = "sigmoid"


CANDIDATES = (
    Candidate("prior", "历史上涨频率（保守基线）", "prior"),
    Candidate("logistic_all", "线性模型 · 全历史", "logistic"),
    Candidate("logistic_3y", "线性模型 · 近三年", "logistic", 756),
    Candidate("tree_all", "浅层树模型 · 全历史", "lightgbm"),
    Candidate("tree_3y", "浅层树模型 · 近三年", "lightgbm", 756),
)
REFERENCE = Candidate("reference", "固定旧模型（净化修正版）", "lightgbm", calibration="isotonic")
PERIODS = {"短期": 5, "中期": 20, "长期": 60}
THRESHOLDS = {5: 0.55, 20: 0.55, 60: 0.60}


def _fit_predict(X, y, latest, candidate, horizon):
    if candidate.window:
        X, y = X.iloc[-candidate.window :], y.iloc[-candidate.window :]
    if candidate.model_type == "prior":
        return np.full(len(latest), float(y.mean())), None
    fit = md.fit_temporal_model(
        X,
        y,
        model_type=candidate.model_type,
        embargo=horizon,
        calibrate=True,
        calibrate_method=candidate.calibration,
    )
    return fit.predict(latest), fit


def _metrics(y, p):
    result = classification_metrics(y, p)
    yv, pv = np.asarray(y), np.asarray(p)
    recalls = [
        (pv[yv == label] >= 0.5).mean() if label == 1 else (pv[yv == label] < 0.5).mean()
        for label in (0, 1)
        if (yv == label).any()
    ]
    result["balanced_accuracy"] = float(np.mean(recalls)) if len(recalls) == 2 else float("nan")
    return result


def select_candidate(X, y, horizon, objective="brier"):
    """只能传入开发段；旧入口按Brier，简易入口可按验证命中率优先选择。"""
    if objective not in ("brier", "accuracy"):
        raise ValueError("未知选型目标。")
    init = int(len(X) * 0.5)
    if init - horizon < 100:
        raise ValueError("样本不足：开发段净化后至少需 100 行初始训练样本。")
    segments = np.array_split(np.arange(init, len(X)), 3)
    rows = []
    for candidate in CANDIDATES:
        probabilities, targets = [], []
        for segment in segments:
            end = int(segment[0]) - horizon
            p, _ = _fit_predict(X.iloc[:end], y.iloc[:end], X.iloc[segment], candidate, horizon)
            probabilities.extend(p)
            targets.extend(y.iloc[segment])
        m = _metrics(targets, probabilities)
        rows.append(
            {
                "key": candidate.key,
                "模型": candidate.name,
                "brier": m["brier"],
                "accuracy": m["accuracy"],
            }
        )
    table = pd.DataFrame(rows)
    ranking = (
        table.sort_values(["accuracy", "brier"], ascending=[False, True], kind="stable")
        if objective == "accuracy"
        else table.sort_values("brier", kind="stable")
    )
    key = ranking.iloc[0]["key"]
    return next(c for c in CANDIDATES if c.key == key), table


def paired_block_interval(y, prob, baseline, horizon, repetitions=500):
    """成块重抽样的命中率差区间，保留相邻预测相关性；不是未来收益保证。"""
    difference = ((np.asarray(prob) >= 0.5) == np.asarray(y)).astype(float) - (
        (np.asarray(baseline) >= 0.5) == np.asarray(y)
    ).astype(float)
    block = max(20, horizon)
    n = len(difference)
    if n < block * 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(repetitions):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        sample = np.concatenate([difference[s : s + block] for s in starts])[:n]
        draws.append(sample.mean())
    return tuple(float(v) for v in np.quantile(draws, [0.025, 0.975]))


@dataclass
class ResearchResult:
    horizon: int
    selected: Candidate
    selection: pd.DataFrame
    dataset: ft.Dataset
    predictions: pd.DataFrame
    scores: pd.DataFrame
    folds: pd.DataFrame
    latest_prob: float
    latest_date: pd.Timestamp
    importance: pd.Series
    calibration: str
    edge_interval: tuple[float, float]
    nonoverlap: dict
    backtest: bt.BacktestResult
    development_end: pd.Timestamp
    threshold: float
    evidence: bool

    @property
    def verdict(self):
        if self.selected.model_type == "prior":
            return "先观察：历史频率胜过复杂模型"
        if not self.evidence:
            return "先观察：尚未证明优于简单基线"
        return "历史测试有优势，仍需继续跟踪"


def run_research(
    nav,
    benchmark=None,
    horizon=5,
    threshold=None,
    cost_bps=15.0,
    feature_profile="standard",
    selection_objective="brier",
):
    """前80%选择，后20%按固定63日节奏再训练；测试结果不改变候选和阈值。"""
    dataset = ft.build_dataset(nav, benchmark, horizon=horizon, feature_profile=feature_profile)
    reference_columns = (
        ft.build_dataset(nav, benchmark, horizon=horizon).feature_names
        if feature_profile != "standard"
        else dataset.feature_names
    )
    X, y = dataset.frame[dataset.feature_names], dataset.frame.label.astype(int)
    split = int(len(X) * 0.8)
    development_end = split - horizon
    if len(X) - split < max(40, horizon * 2):
        raise ValueError("末段测试样本不足，请使用更长历史或较短周期。")
    selected, selection = select_candidate(
        X.iloc[:development_end],
        y.iloc[:development_end],
        horizon,
        objective=selection_objective,
    )
    baseline = CANDIDATES[0]
    rows, folds = [], []
    # 决策规则在看测试答案之前固定；每63个净值交易日更新模型，不挑最佳重训时点。
    for start in range(split, len(X), 63):
        stop = min(start + 63, len(X))
        train_end = start - horizon
        current = X.iloc[start:stop]
        probabilities = {}
        for key, candidate in (
            ("selected", selected),
            ("baseline", baseline),
            ("reference", REFERENCE),
        ):
            columns = reference_columns if key == "reference" else dataset.feature_names
            p, _ = _fit_predict(
                X.iloc[:train_end][columns],
                y.iloc[:train_end],
                current[columns],
                candidate,
                horizon,
            )
            probabilities[key] = p
        part = pd.DataFrame(probabilities, index=current.index)
        part["actual"] = y.loc[part.index]
        rows.append(part)
        m = _metrics(part.actual, part.selected)
        folds.append(
            {
                "训练截止": str(X.index[train_end - 1].date()),
                "测试起点": str(current.index[0].date()),
                "测试终点": str(current.index[-1].date()),
                "样本数": len(part),
                "accuracy": m["accuracy"],
                "brier": m["brier"],
                "baseline_accuracy": _metrics(part.actual, part.baseline)["accuracy"],
            }
        )
    predictions = pd.concat(rows)
    scores = pd.DataFrame(
        {
            key: _metrics(predictions.actual, predictions[key])
            for key in ("selected", "baseline", "reference")
        }
    ).T
    interval = paired_block_interval(
        predictions.actual, predictions.selected, predictions.baseline, horizon
    )
    spaced = predictions.iloc[::horizon]
    nonoverlap = {
        "n": len(spaced),
        "accuracy": _metrics(spaced.actual, spaced.selected)["accuracy"],
        "baseline_accuracy": _metrics(spaced.actual, spaced.baseline)["accuracy"],
    }
    latest, final_fit = _fit_predict(X, y, dataset.latest, selected, horizon)
    importance = (
        md.feature_importance(final_fit.model, dataset.feature_names)
        if final_fit is not None
        else pd.Series(dtype=float)
    )
    calibration = (
        final_fit.calibrator[0]
        if final_fit and final_fit.calibrator
        else ("历史频率（无需校准）" if selected.model_type == "prior" else "未校准（样本不足）")
    )
    threshold = threshold if threshold is not None else THRESHOLDS.get(horizon, 0.55)
    backtest = bt.backtest_holding(
        predictions.selected, nav, horizon, threshold=threshold, cost_bps=cost_bps
    )
    evidence = bool(
        selected.model_type != "prior"
        and interval[0] > 0
        and scores.loc["selected", "brier"] < scores.loc["baseline", "brier"]
        and len(predictions) // max(20, horizon) >= 10
        and nonoverlap["n"] >= 30
    )
    return ResearchResult(
        horizon,
        selected,
        selection,
        dataset,
        predictions,
        scores,
        pd.DataFrame(folds),
        float(latest[-1]),
        dataset.latest_date,
        importance,
        calibration,
        interval,
        nonoverlap,
        backtest,
        X.index[development_end - 1],
        threshold,
        evidence,
    )
