"""增强策略历史对照：九组结果全量保存，不挑选赢家。"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from fund_signal.data import load_sample_index, load_sample_nav  # noqa: E402
from fund_signal.nav_quality import prepare_nav  # noqa: E402
from fund_signal.research import PERIODS, run_research  # noqa: E402
from fund_signal.strategy import POLICIES, policy_state, simulate_policy  # noqa: E402

OUTPUT = ROOT / "reports" / "upgrade-v2"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    benchmark = load_sample_index()
    for code in ("000001", "320007", "161725"):
        prepared = prepare_nav(load_sample_nav(code))
        for name, horizon in PERIODS.items():
            r = run_research(prepared.nav, benchmark, horizon, feature_profile="period")
            ledger = simulate_policy(
                r.predictions.selected,
                prepared.nav,
                policy_state(prepared.nav, horizon),
                horizon,
                model_enabled=r.selected.model_type != "prior",
            )
            sm, bm = ledger.strategy_metrics, ledger.benchmark_metrics
            row = dict(
                code=code,
                period=name,
                horizon=horizon,
                model=r.selected.key,
                accuracy=r.scores.loc["selected", "accuracy"],
                reference_accuracy=r.scores.loc["reference", "accuracy"],
                baseline_accuracy=r.scores.loc["baseline", "accuracy"],
                brier=r.scores.loc["selected", "brier"],
                evidence=r.evidence,
                interval_low=r.edge_interval[0],
                interval_high=r.edge_interval[1],
                samples=len(r.predictions),
                nonoverlap=r.nonoverlap["n"],
                strategy_return=sm["total_return"],
                hold_net_return=bm["total_return"],
                strategy_drawdown=sm["max_drawdown"],
                hold_drawdown=bm["max_drawdown"],
                trades=sm["n_trades"],
                cost_bps=15.0,
                adjusted=prepared.adjusted,
                start=str(ledger.daily.index[0].date()),
                end=str(ledger.daily.index[-1].date()),
                data_until=str(prepared.nav.date.max().date()),
            )
            rows.append(row)
            prefix = f"{code}_{horizon}d"
            r.predictions.to_csv(OUTPUT / f"{prefix}_predictions.csv", encoding="utf-8-sig")
            r.selection.to_csv(
                OUTPUT / f"{prefix}_development.csv", index=False, encoding="utf-8-sig"
            )
            ledger.daily.to_csv(OUTPUT / f"{prefix}_ledger.csv", encoding="utf-8-sig")
            print(
                f"{code} {name}: 增强 {row['accuracy']:.1%} / 固定旧模型 {row['reference_accuracy']:.1%} / 基线 {row['baseline_accuracy']:.1%}; 扣费 {row['strategy_return']:.1%} / 持有 {row['hold_net_return']:.1%}; 成交 {row['trades']}",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUTPUT / "benchmark.csv", index=False, encoding="utf-8-sig")
    text = [
        "# 增强策略v2历史报告",
        "",
        "所有参数在本次试验前固定。测试历史已经在前轮研究中见过，本报告不是全新的独立验证。未复权样例不能产生当期买卖建议。",
        "旧固定模型只用原特征；三种模型在同一期限、同一测试日期计分。新增长窗口特征会改变有效样本起点，不能把首轮与本轮数字差直接归因于算法。",
        "",
        "|基金|周期|选中|增强命中|旧固定模型|简单基线|扣费策略|扣费持有|策略回撤|成交|优势诊断|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    text += [
        f"|{r['code']}|{r['period']}|{r['model']}|{r['accuracy']:.1%}|{r['reference_accuracy']:.1%}|{r['baseline_accuracy']:.1%}|{r['strategy_return']:.1%}|{r['hold_net_return']:.1%}|{r['strategy_drawdown']:.1%}|{r['trades']}|{'通过' if r['evidence'] else '未通过'}|"
        for r in rows
    ]
    text += [
        "",
        "## 口径",
        "- 现金+份额记账，成交T+1，每周期评估一次，非成交日不再平衡；首买、调仓、末日清仓实扣单边15基点。持有基准同日历同费率。",
        "- 开发段若历史频率胜出，增强策略不依模型交易，因此可能全程现金、收益为0；0不表示模型准确率提高。",
        "- 历史交易不使用整个测试段的优势诊断过滤；当期建议才额外检查证据、扣费收益/回撤/成交次数、复权和日期。",
        "- 短、中、长期分别5/20/60个净值交易日；60日不是多年配置。规则和候选并非最优参数。",
        "- 分红资料缺失时保留未复权标记；模拟未包含短赎费、到账冻结、限购和再投资确认延迟。",
        "- 原首轮报告保留在上级目录；本轮包含全部退步、没有优势和零成交结果。",
    ]
    (OUTPUT / "benchmark.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    paths = list((ROOT / "fund_signal").glob("*.py")) + list(
        (ROOT / "examples/sample_data").glob("*.csv")
    )
    manifest = dict(
        created=pd.Timestamp.now().isoformat(),
        cost_bps=15,
        policies={str(k): asdict(v) for k, v in POLICIES.items()},
        sha256={
            str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    )
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
