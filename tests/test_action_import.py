# free signals: https://194-242-56-10.sslip.io/m/gh
"""动作说明随应用包提供，不依赖启动目录中碰巧存在同名脚本。"""

import os
import subprocess
import sys
from pathlib import Path


def test_action_module_imports_outside_project_directory(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            "-c",
            f"import sys; sys.path.insert(0, {str(root)!r}); "
            "from fund_signal.action_summary import action_reasons, summarize_action; "
            "assert callable(action_reasons) and callable(summarize_action)",
        ],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONUTF8="1"),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
