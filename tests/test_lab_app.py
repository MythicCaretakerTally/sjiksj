# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""新版首页、离线分析与参数切换的真实页面回归。"""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parent.parent / "simple_app.py"


def test_welcome_without_network():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    assert "看明白" in at.title[0].value
    assert at.radio[0].value == "离线体验"
    assert at.button[0].label == "开始分析"


def test_offline_analysis_all_periods_and_switch():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.button[0].click().run(timeout=180)
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.tabs) == 4
    assert len(at.session_state["report"]["results"]) == 3
    assert any("历史样例" in w.value for w in at.warning)
    at.radio(key="detail_period").set_value("长期").run()
    assert not at.exception
    assert at.session_state["report"]["results"]["长期"].horizon == 60
    next(b for b in at.button if b.label == "清除本次结果").click().run()
    assert not at.exception
    assert "report" not in at.session_state


def test_empty_periods_rejected():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.multiselect[0].set_value([]).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("至少选择" in e.value for e in at.error)
