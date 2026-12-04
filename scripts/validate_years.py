# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""复用已保存的真实净值快照，执行逐年事前选型并保存全量证据。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from fund_signal.annual_validation import validate_year  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT / "reports/live-validation/20261108-141832"
    )
    parser.add_argument("--codes", nargs="+", default=["000001", "161725"])
    parser.add_argument("--years", nargs="+", type=int, default=list(range(2019, 2026)))
    parser.add_argument("--days", nargs="+", type=int, default=[5, 20, 60])
    args = parser.parse_args()
    output = ROOT / "reports/yearly" / pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    inputs, rows = [], []
    benchmark_path = args.source / "沪深300.csv"
    benchmark = pd.read_csv(benchmark_path, parse_dates=["date"])
    inputs.append(benchmark_path)
    for code in args.codes:
        path = args.source / f"{code}_nav.csv"
        inputs.append(path)
        nav = pd.read_csv(path, parse_dates=["date"])
        for horizon in args.days:
            for year in args.years:
                result = validate_year(
                    nav, benchmark, year=year, horizon=horizon, objective="accuracy"
                )
                row = {"code": code, **result.summary}
                rows.append(row)
                prefix = f"{code}_{horizon}d_{year}"
                if result.ledger is not None:
                    result.predictions.to_csv(output / f"{prefix}_predictions.csv")
                    result.ledger.daily.to_csv(output / f"{prefix}_ledger.csv")
                    result.cap_ledger.daily.to_csv(output / f"{prefix}_cap_hold.csv")
                    result.folds.to_csv(output / f"{prefix}_folds.csv", index=False)
                    result.selection.to_csv(output / f"{prefix}_selection.csv", index=False)
                print(
                    f"{prefix} {row['status']} 收益{row.get('strategy_return', float('nan')):.1%}"
                    f" / 同上限持有{row.get('cap_hold_return', float('nan')):.1%}"
                    f" / 成交{row.get('trades', 0)}",
                    flush=True,
                )
    table = pd.DataFrame(rows)
    table.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# 往年滚动验证",
        "",
        "每年年初开发段按滚动命中率选型；年内只用已成熟标签，每63个有效特征日重训。",
        "每年重新从单位资金开始，T+1成交，只评价年内完整窗口；列出实际日期，非全年连续投资。",
        "统一单边15基点，未包含持有天数对应短赎费。环境拦截未加入该历史账本。",
        "数据是此前已保存的联网复权快照，属于历史复核，不是前瞻验证；不据此自动修改阈值。",
        "未评价的年份与失败结果均保留。零成交不证明预测能力；同上限持有也只是比较基准。",
        "",
        "|基金|天数|年份|状态|命中|基线|扣费收益|同上限持有|全仓持有|回撤|成交|",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["status"] == "insufficient":
            lines.append(f"|{r['code']}|{r['horizon']}|{r['year']}|样本不足：{r['reason']}|||||||")
        else:
            lines.append(
                f"|{r['code']}|{r['horizon']}|{r['year']}|{r['status']}|"
                f"{r['selected_accuracy']:.1%}|{r['baseline_accuracy']:.1%}|"
                f"{r['strategy_return']:.1%}|{r['cap_hold_return']:.1%}|"
                f"{r['full_hold_return']:.1%}|{r['strategy_drawdown']:.1%}|{r['trades']}|"
            )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    sources = [
        *sorted((ROOT / "fund_signal").glob("*.py")),
        Path(__file__).resolve(),
    ]
    manifest = {
        "config": {
            "years": args.years,
            "days": args.days,
            "codes": args.codes,
            "objective": "accuracy",
        },
        "inputs": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "source": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
        "outputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob("*.csv")
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"报告：{output}", flush=True)


if __name__ == "__main__":
    main()
