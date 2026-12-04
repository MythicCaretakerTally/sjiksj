"""核对改进版报告，不再使用原项目的过期硬编码声明。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fund_signal.metrics import performance_metrics  # noqa: E402


def main():
    folder = ROOT / "reports"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["source_sha256"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, (
            f"实验代码改变，请重跑 benchmark_lab.py：{relative}"
        )
    for name, expected in manifest["sample_sha256"].items():
        assert (
            hashlib.sha256((ROOT / "examples" / "sample_data" / name).read_bytes()).hexdigest()
            == expected
        )
    summary = pd.read_csv(folder / "benchmark.csv", dtype={"基金": str})
    assert len(summary) == 9, "报告必须保留三只基金×三个周期，不得只保留最好结果"
    for row in summary.to_dict("records"):
        prefix = f"{row['基金']}_{row['持有日']}d"
        p = pd.read_csv(folder / f"{prefix}_predictions.csv")
        ledger = pd.read_csv(folder / f"{prefix}_ledger.csv")
        for key, name in [
            ("selected", "改进命中率"),
            ("baseline", "简单基线命中率"),
            ("reference", "固定旧模型命中率"),
        ]:
            actual = ((p[key] >= 0.5) == p.actual).mean()
            assert np.isclose(actual, row[name]), (prefix, name)
        assert np.isclose(performance_metrics(ledger.strategy_ret)["total_return"], row["策略累计"])
        assert np.isclose(
            performance_metrics(ledger.benchmark_ret)["total_return"], row["持有累计毛收益"]
        )
        assert ledger.end_position.iloc[-1] == 0
        assert len(p) == row["样本数"]
    print("PASS: 9组完整报告、27项准确率、18项账户收益、退出仓位及数据/代码指纹均一致。")


if __name__ == "__main__":
    main()
