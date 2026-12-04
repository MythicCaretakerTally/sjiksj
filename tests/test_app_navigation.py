"""原完整工作台为默认，简易入口附加，高级参数和原结果页必须保留。"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_default_entry_preserves_parameter_controls():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception
    assert {s.label for s in at.slider} >= {
        "预测周期（交易日）",
        "初始训练集占比",
        "滚动验证折数",
        "单边成本（基点）",
    }
    assert {s.label for s in at.selectbox} >= {"参数预设", "基准指数", "模型类型"}
    assert {t.label for t in at.toggle} >= {
        "样本外概率校准",
        "净化间隔（防标签重叠泄漏）",
        "启用实时数据",
        "粒子背景",
    }


def test_additional_research_page_is_accessible():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.switch_page("simple_app.py").run()
    assert not at.exception
    assert "看明白" in at.title[0].value
    at.switch_page("advanced_app.py").run()
    assert not at.exception
    assert any(s.label == "模型类型" for s in at.selectbox)


def test_workbench_has_visible_short_medium_long_controls():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.switch_page("advanced_app.py").run()
    assert at.button(key="fs_multiperiod").label == "查看短中长期三周期对照"
    for choice, days in [
        ("短期 · 5日（约一周）", 5),
        ("中期 · 20日（约一月）", 20),
        ("长期 · 60日（约一季度）", 60),
    ]:
        at.selectbox(key="fs_period_choice").set_value(choice).run()
        assert not at.exception
        assert at.slider(key="fs_horizon").value == days
    at.slider(key="fs_horizon").set_value(10).run()
    assert at.selectbox(key="fs_period_choice").value == "自定义"
    at.button(key="fs_multiperiod").click().run()
    assert not at.exception
    assert "长短期策略" in at.title[0].value


@pytest.mark.parametrize("horizon", [1, 60])
def test_full_workbench_analysis_keeps_advice_and_all_result_pages(horizon):
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.switch_page("advanced_app.py").run()
    at.radio(key="fs_source").set_value("local")
    at.selectbox(key="fs_model_type").set_value("logistic")
    at.toggle(key="fs_realtime").set_value(False)
    at.slider(key="fs_horizon").set_value(horizon)
    at.button(key="fs_run").click().run(timeout=180)
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.session_state["fs_result"].config.horizon == horizon
    assert len(at.tabs) == 10
    assert "操作建议" in at.tabs[0].label
    assert {t.label for t in at.tabs} >= {
        "💰 回测",
        "🧭 风控与仓位",
        "🛡️ 精度审计",
        "🔍 数据探索",
        "📋 数据与导出",
    }
    text = "\n".join(m.value for m in at.markdown)
    assert "上涨概率不是历史命中率" in text
    assert "不代表必须清仓" in text
