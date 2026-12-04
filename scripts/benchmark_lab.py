# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""复现实验，不会按测试结果自动改参数。"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from fund_signal.data import load_sample_index, load_sample_nav  # noqa: E402
from fund_signal.research import CANDIDATES, PERIODS, run_research  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--codes", nargs="+", default=["000001", "320007", "161725"])
    parser.add_argument("--output", default=str(ROOT / "reports"))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    bench = load_sample_index()
    for code in args.codes:
        nav = load_sample_nav(code)
        for period, horizon in PERIODS.items():
            r = run_research(nav, bench, horizon)
            row = {
                "基金": code,
                "周期": period,
                "持有日": horizon,
                "选中模型": r.selected.name,
                "改进命中率": r.scores.loc["selected", "accuracy"],
                "固定旧模型命中率": r.scores.loc["reference", "accuracy"],
                "简单基线命中率": r.scores.loc["baseline", "accuracy"],
                "改进Brier": r.scores.loc["selected", "brier"],
                "固定旧模型Brier": r.scores.loc["reference", "brier"],
                "基线Brier": r.scores.loc["baseline", "brier"],
                "相对基线差值下界": r.edge_interval[0],
                "相对基线差值上界": r.edge_interval[1],
                "样本数": len(r.predictions),
                "非重叠样本数": r.nonoverlap["n"],
                "通过优势诊断": r.evidence,
                "最新概率": r.latest_prob,
                "测试开始": str(r.predictions.index[0].date()),
                "测试结束": str(r.predictions.index[-1].date()),
                "数据截至": str(nav.date.max().date()),
                "策略累计": r.backtest.strategy_metrics["total_return"],
                "持有累计毛收益": r.backtest.benchmark_metrics["total_return"],
            }
            rows.append(row)
            r.predictions.to_csv(
                output / f"{code}_{horizon}d_predictions.csv", encoding="utf-8-sig"
            )
            r.selection.to_csv(
                output / f"{code}_{horizon}d_development.csv", index=False, encoding="utf-8-sig"
            )
            r.backtest.daily.to_csv(output / f"{code}_{horizon}d_ledger.csv", encoding="utf-8-sig")
            print(
                f"{code} {period}: {row['改进命中率']:.1%} / 旧模型 "
                f"{row['固定旧模型命中率']:.1%} / 基线 {row['简单基线命中率']:.1%}",
                flush=True,
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "benchmark.csv", index=False, encoding="utf-8-sig")
    summary = [
        "# 独立改进版历史对照报告",
        "",
        "这是一份历史样例实验，不是实时预测或收益承诺。候选和阈值在测试前固定；"
        "固定旧模型已修正净化口径，并非原版数字的直接复用。",
        "",
        "|基金|周期|选中方案|改进命中|固定旧模型|简单基线|通过优势诊断|",
        "|---|---|---|---:|---:|---:|---|",
    ]
    summary.extend(
        f"|{row['基金']}|{row['周期']}|{row['选中模型']}|{row['改进命中率']:.1%}|"
        f"{row['固定旧模型命中率']:.1%}|{row['简单基线命中率']:.1%}|"
        f"{'是' if row['通过优势诊断'] else '否'}|"
        for row in rows
    )
    summary += [
        "",
        "## 解释与边界",
        "- 所有留出段预测均计入命中率，覆盖率100%；预测有重叠，不能当成独立样本。",
        "- 方案按开发段 Brier（概率误差）选出，不保证测试命中率最高，也不按收益选模型。",
        "- 历史频率胜出，不代表模型发现了可交易规律；真实优势要看相对基线的区间与稳定性。",
        "- 末段按固定63交易日节奏重训，只用当时已知标签；最新模型使用全部已知标签重训。",
        "- 报告包含未改善结果，不因本次测试结果反复改候选。后续研究应另留未看过的数据。",
        "- 长期指60个净值交易日（约一季度），不是多年配置模型。",
        "- 单位净值未复权；模拟统一单边15基点费用，无到账冻结期和差异化赎回费。",
        "- 每个基金/周期的预测、开发段评分和逐日账本另存CSV；完整指标见benchmark.csv。",
    ]
    (output / "benchmark.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    files = list((ROOT / "examples" / "sample_data").glob("*.csv"))
    import lightgbm
    import numpy
    import sklearn

    manifest = {
        "created": pd.Timestamp.now().isoformat(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "candidate_keys": [c.key for c in CANDIDATES],
        "seed": 42,
        "holdout": 0.2,
        "selection_metric": "Brier",
        "retrain_every": 63,
        "cost_bps": 15,
        "sample_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "source_sha256": {
            str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "fund_signal").glob("*.py")
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
