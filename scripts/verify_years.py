# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""独立核对历年报告的预测、标签成熟边界、账户收益和输入输出指纹。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fund_signal.metrics import performance_metrics  # noqa: E402
from fund_signal.strategy import policy_state, simulate_policy  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for collection, base in (("inputs", Path()), ("source", ROOT), ("outputs", folder)):
        for name, digest in manifest[collection].items():
            assert hashlib.sha256((base / name).read_bytes()).hexdigest() == digest, name
    config = manifest["config"]
    table = pd.read_csv(folder / "summary.csv", dtype={"code": str})
    assert len(table) == len(config["years"]) * len(config["days"]) * len(config["codes"])
    source = Path(next(iter(manifest["inputs"]))).parent
    checked = 0
    for row in table.itertuples():
        if row.status == "insufficient":
            assert pd.notna(row.reason)
            continue
        prefix = f"{row.code}_{row.horizon}d_{row.year}"
        nav = pd.read_csv(source / f"{row.code}_nav.csv", parse_dates=["date"])
        nav = nav.loc[nav.date <= f"{row.year}-12-31"]
        pred = pd.read_csv(folder / f"{prefix}_predictions.csv", index_col=0, parse_dates=True)
        pred["exit_date"] = pd.to_datetime(pred.exit_date)
        daily = pd.read_csv(folder / f"{prefix}_ledger.csv", index_col=0, parse_dates=True)
        cap = pd.read_csv(folder / f"{prefix}_cap_hold.csv", index_col=0, parse_dates=True)
        folds = pd.read_csv(folder / f"{prefix}_folds.csv")
        assert (pd.to_datetime(folds.label_until) < pd.to_datetime(folds.test_start)).all()
        assert pd.Timestamp(row.selection_label_until) < pd.Timestamp(row.year, 1, 1)
        assert pred.index.min().year == row.year and pred.exit_date.max().year == row.year
        prices = nav.set_index("date").nav
        returns = prices.shift(-(int(row.horizon) + 1)) / prices.shift(-1) - 1
        assert np.array_equal(pred.actual, (returns.loc[pred.index] > 0).astype(int))
        for key in ("selected", "baseline", "reference"):
            actual = ((pred[key] >= 0.5) == pred.actual).mean()
            assert np.isclose(actual, getattr(row, f"{key}_accuracy"))
        assert len(pred) == row.samples
        assert daily.index.equals(cap.index)
        for frame, returns_column in ((daily, "strategy_ret"), (cap, "strategy_ret")):
            assert np.allclose(frame.equity, frame.cash + frame.shares * frame.price)
            assert np.isclose(frame.equity.iloc[-1], (1 + frame[returns_column]).prod())
            assert np.allclose(frame.cost, frame.turnover * row.cost_bps / 10000)
            assert frame.shares.iloc[-1] == 0
        assert np.isclose((1 + daily.strategy_ret).prod() - 1, row.strategy_return)
        assert np.isclose((1 + daily.benchmark_ret).prod() - 1, row.full_hold_return)
        assert np.isclose((1 + cap.strategy_ret).prod() - 1, row.cap_hold_return)
        assert np.isclose(
            performance_metrics(daily.strategy_ret)["max_drawdown"], row.strategy_drawdown
        )
        assert (daily.turnover > 1e-10).sum() == row.trades
        rebuilt = simulate_policy(
            pred.selected,
            nav.loc[nav.date >= f"{row.year}-01-01"],
            policy_state(nav, int(row.horizon)),
            int(row.horizon),
            cost_bps=row.cost_bps,
            model_enabled=row.model != "prior",
        )
        assert daily.index.equals(rebuilt.daily.index)
        assert np.allclose(daily.equity, rebuilt.daily.equity)
        checked += 1
    print(
        f"历年验算通过：{len(table)}组完整保留，{checked}组核对标签、"
        "训练成熟边界、三类命中率、三类收益、费用与真实账户重建、源文件指纹。"
    )


if __name__ == "__main__":
    main()
