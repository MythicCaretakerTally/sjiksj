"""抓取真实数据并保存完整策略验收快照；示例仓位不代表用户持仓。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from fund_signal.decision import build_plan, plan_markdown  # noqa: E402
from fund_signal.market_context import market_context  # noqa: E402
from fund_signal.online_data import fetch_market_history, fetch_prepared_nav  # noqa: E402
from fund_signal.research import PERIODS, run_research  # noqa: E402
from fund_signal.strategy import policy_state, simulate_policy  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codes", nargs="+", default=["000001", "161725"])
    args = parser.parse_args()
    stamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    folder = ROOT / "reports" / "live-validation" / stamp
    folder.mkdir(parents=True, exist_ok=False)
    histories, warnings = fetch_market_history()
    for name, history in histories.items():
        history.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    rows, documents = (
        [],
        [
            "# 真实联网策略验收",
            "示例设置：总资产10000元，当前仓位0%，自设上限30%，单次最多调整5个百分点。"
            "此处选择按A股偏股基金检查环境，仅用于功能验收，不是用户持仓或自动下单。"
            "当前环境过滤只作用于当期计划，历史账本仍按原模型策略计算。",
        ],
    )
    for code in args.codes:
        prepared = fetch_prepared_nav(code)
        prepared.raw.to_csv(folder / f"{code}_raw.csv", index=False, encoding="utf-8-sig")
        prepared.nav.to_csv(folder / f"{code}_nav.csv", index=False, encoding="utf-8-sig")
        context = market_context(histories, asof=prepared.nav.date.max())
        documents.extend([f"## {code}", *prepared.notes, f"A股环境：{context['label']}"])
        for name, horizon in PERIODS.items():
            r = run_research(
                prepared.nav,
                histories.get("沪深300"),
                horizon,
                cost_bps=15,
                feature_profile="period",
            )
            ledger = simulate_policy(
                r.predictions.selected,
                prepared.nav,
                policy_state(prepared.nav, horizon),
                horizon,
                cost_bps=15,
                model_enabled=r.selected.model_type != "prior",
            )
            sm, bm = ledger.strategy_metrics, ledger.benchmark_metrics
            net_edge = (
                sm["total_return"] > bm["total_return"]
                and sm["n_trades"] >= 10
                and sm["max_drawdown"] >= bm["max_drawdown"]
            )
            plan = build_plan(
                nav=prepared.nav,
                prob=r.latest_prob,
                horizon=horizon,
                current_weight=0,
                capital=10000,
                limit=0.3,
                max_step=0.05,
                adjusted=prepared.adjusted,
                evidence=r.evidence,
                net_edge=net_edge,
                latest_date=r.latest_date,
                market=context,
                equity_fund=True,
            )
            prefix = f"{code}_{horizon}d"
            r.predictions.to_csv(folder / f"{prefix}_predictions.csv", encoding="utf-8-sig")
            ledger.daily.to_csv(folder / f"{prefix}_ledger.csv", encoding="utf-8-sig")
            r.selection.to_csv(folder / f"{prefix}_selection.csv", index=False)
            documents.append(plan_markdown(f"{code} {name}", plan))
            rows.append(
                {
                    "code": code,
                    "period": name,
                    "until": str(r.latest_date.date()),
                    "adjusted": prepared.adjusted,
                    "model": r.selected.key,
                    "latest_prob": r.latest_prob,
                    "test_accuracy": r.scores.loc["selected", "accuracy"],
                    "baseline_accuracy": r.scores.loc["baseline", "accuracy"],
                    "reference_accuracy": r.scores.loc["reference", "accuracy"],
                    "evidence": bool(r.evidence),
                    "strategy_return": sm["total_return"],
                    "hold_return": bm["total_return"],
                    "trades": sm["n_trades"],
                    "market": context["status"],
                    "action": plan["headline"],
                }
            )
            print(
                f"{code} {name} {r.latest_date.date()}：{plan['headline']}；"
                f"概率{r.latest_prob:.1%}，历史命中{r.scores.loc['selected', 'accuracy']:.1%}",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(folder / "summary.csv", index=False, encoding="utf-8-sig")
    (folder / "plans.md").write_text("\n\n".join(documents), encoding="utf-8")
    files = [
        *sorted((ROOT / "fund_signal").glob("*.py")),
        ROOT / "strategy_app.py",
        Path(__file__).resolve(),
    ]
    manifest = {
        "captured_at": stamp,
        "warnings": warnings,
        "code": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
        "data": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.csv")},
        "note": "联网历史用于功能验收；不是独立前瞻收益证明，不从该结果修改阈值。",
    }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已保存：{folder}", flush=True)


if __name__ == "__main__":
    main()
