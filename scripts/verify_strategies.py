"""从保存的全部预测与份额账本独立验算v2报告。"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fund_signal.data import load_sample_nav  # noqa: E402
from fund_signal.metrics import performance_metrics  # noqa: E402
from fund_signal.strategy import policy_state, simulate_policy  # noqa: E402

output = ROOT / "reports/upgrade-v2"
manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
for name, digest in manifest["sha256"].items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
summary = pd.read_csv(output / "benchmark.csv", dtype={"code": str})
assert len(summary) == 9
assert set(zip(summary.code, summary.horizon, strict=True)) == {
    (c, h) for c in ("000001", "320007", "161725") for h in (5, 20, 60)
}
for r in summary.itertuples():
    prefix = f"{r.code}_{r.horizon}d"
    pred = pd.read_csv(output / f"{prefix}_predictions.csv", index_col=0, parse_dates=True)
    daily = pd.read_csv(output / f"{prefix}_ledger.csv", index_col=0, parse_dates=True)
    assert len(pred) == r.samples
    for column, expected in (
        ("selected", r.accuracy),
        ("reference", r.reference_accuracy),
        ("baseline", r.baseline_accuracy),
    ):
        assert np.isclose(((pred[column] >= 0.5) == pred.actual).mean(), expected)
    assert np.allclose(daily.equity, daily.cash + daily.shares * daily.price)
    assert np.allclose(daily.cost, daily.turnover * r.cost_bps / 10000)
    assert np.isclose((1 + daily.strategy_ret).prod() - 1, r.strategy_return)
    assert np.isclose((1 + daily.benchmark_ret).prod() - 1, r.hold_net_return)
    assert np.isclose(performance_metrics(daily.strategy_ret)["max_drawdown"], r.strategy_drawdown)
    assert np.isclose(performance_metrics(daily.benchmark_ret)["max_drawdown"], r.hold_drawdown)
    assert (daily.turnover > 1e-10).sum() == r.trades
    assert daily.shares.iloc[-1] == 0
    # 重新从预测与净值还原调仓，避免只校验自洽的伪账本。
    nav = load_sample_nav(r.code)
    rebuilt = simulate_policy(
        pred.selected,
        nav,
        policy_state(nav, r.horizon),
        r.horizon,
        cost_bps=r.cost_bps,
        model_enabled=r.model != "prior",
    )
    assert daily.index.equals(rebuilt.daily.index)
    assert np.allclose(daily.equity, rebuilt.daily.equity)
    assert np.allclose(daily.turnover, rebuilt.daily.turnover)
print("v2验算通过：9组、27项命中率、18项扣费收益、18项回撤、真实调仓账本及源码/数据指纹。")
