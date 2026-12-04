"""本地启动器；自动选择空闲端口，不终止已有服务。"""

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    candidates = [
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
        Path(sys.executable),
    ]
    if shutil.which("python"):
        candidates.append(Path(shutil.which("python")))
    python = None
    for executable in dict.fromkeys(candidates):
        if executable.exists():
            check = subprocess.run(
                [str(executable), "-c", "import streamlit,pandas,sklearn,lightgbm,plotly"],
                capture_output=True,
                timeout=30,
                cwd=root,
            )
            if check.returncode == 0:
                python = str(executable)
                break
    if python is None:
        print("No usable Python environment. Install requirements.txt, then retry.")
        return 1
    for port in range(8502, 8602):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                break
            except OSError:
                continue
    else:
        print("No free local port. Existing services have NOT been stopped.")
        return 1
    print(f"Fund Signal Lab: http://127.0.0.1:{port}", flush=True)
    env = dict(os.environ, PYTHONUTF8="1")
    env["PYTHONPATH"] = str(root) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return subprocess.call(
        [
            python,
            "-m",
            "streamlit",
            "run",
            str(root / "app.py"),
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--server.headless=false",
        ],
        cwd=root,
        env=env,
    )


if __name__ == "__main__":
    raise SystemExit(main())
