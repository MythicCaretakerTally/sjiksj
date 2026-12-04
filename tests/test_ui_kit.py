# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from ui_kit import build_nav_figure


def test_importing_shared_theme_does_not_render_workbench():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from unittest.mock import patch; "
            "guard = patch('streamlit.set_page_config', side_effect=AssertionError('page rendered')); "
            "guard.start(); import advanced_app",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_nav_chart_is_historical_and_rolling_uses_full_history():
    nav = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=320), "nav": np.arange(1, 321)})
    figure = build_nav_figure(nav, dark=False)
    assert len(figure.data[0].x) == 260
    assert figure.data[0].x[-1] == nav.date.iloc[-1]
    assert figure.data[0].y[-1] == 320
    assert figure.data[1].y[0] == nav.nav.iloc[1:61].mean()
    assert len(figure.data) == 2
    pd.testing.assert_series_equal(nav.nav, pd.Series(np.arange(1, 321), name="nav"))


def test_nav_chart_dark_palette_and_short_history():
    nav = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "nav": [1.2]})
    figure = build_nav_figure(nav, dark=True)
    assert figure.layout.font.color == "#E7EBF1"
    assert np.isnan(figure.data[1].y[0])


def test_easy_page_keeps_original_theme_controls():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "easy_app.py").run(timeout=30)
    assert not app.exception
    assert app.radio(key="fs_theme_radio").value == "light"
    app.radio(key="fs_theme_radio").set_value("dark").run()
    assert app.session_state["fs_theme"] == "dark"
    assert not app.exception
    assert app.text_input(key="easy_code").value == "000001"
    assert app.number_input(key="easy_days").value == 20
