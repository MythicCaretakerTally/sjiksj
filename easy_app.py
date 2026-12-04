# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""普通用户入口：只需代码与天数，保留独立高级页面。"""

import streamlit as st

from fund_signal.easy_service import analyze_code
from ui_kit import empty_state, fact_cards, intro_steps, nav_chart, section_label, shell

st.set_page_config(page_title="基金简易分析", page_icon="🔎", layout="wide")
shell("简易分析", "01")
st.title("基金简易分析")
st.write("少一点调参，多一点依据。输入代码与天数，先看结论，再看为什么。")
intro_steps()

with st.form("easy_form"):
    section_label("01", "从这里开始", "自动核验数据与比较模型，无需设置算法参数。")
    a, b = st.columns([2, 1])
    previous = st.session_state.get("easy_report", {})
    code = a.text_input("基金代码", previous.get("code", "000001"), key="easy_code").strip()
    days = int(
        b.number_input(
            "预测天数（净值交易日）", 1, 252, previous.get("horizon", 20), key="easy_days"
        )
    )
    run = st.form_submit_button("开始分析", type="primary", key="easy_run", width="stretch")
st.caption("支持1～252个交易日；5日约一周，20日约一月，60日约一季度。期限越长，验证所需历史越多。")
if run:
    st.session_state.pop("easy_report", None)
    try:
        with st.spinner("正在核验净值、读取市场数据并自动比较模型，首次分析需要一些时间…"):
            st.session_state.easy_report = analyze_code(code, days)
    except Exception as err:
        st.error(f"本次分析未完成：{err}")
report = st.session_state.get("easy_report")
if not report:
    empty_state(
        "策略，从理解一只基金开始",
        "输入代码后点击「开始分析」，这里会显示方向判断、操作条件和验证依据。"
        "原调参和全部结果页继续保留在左侧「完整工作台」。",
    )
    with st.expander("不知道代码？先了解怎么用"):
        st.write(
            "基金代码是基金名称旁的6位数字，例如000001。"
            "预测天数按净值交易日计算，20日约一个月；较长期限需要更长的历史数据。"
        )
        st.caption("不保证收益，也不会把上涨概率当作买入指令；已有持仓可在策略页选填。")
    st.stop()
if (report["code"], report["horizon"]) != (code, days):
    st.warning("代码或天数已改变，请点击「开始分析」更新结果。")
    st.stop()
r = report["research"]
st.subheader(f"{report['profile']['name']} · {days}交易日")
st.caption(
    f"基金类型：{report['profile']['type']}｜数据截至{report['prepared'].nav.date.max().date()}｜"
    f"取数时间：{report['captured']}"
)
fact_cards(
    [
        ("分析期限", f"{days} 交易日", "按你选择的期限独立训练"),
        (
            "净值口径",
            "已核对复权" if report["prepared"].adjusted else "尚未完成复权",
            "同源事件核验，非独立认证",
        ),
        ("历史模型命中", f"{r.scores.loc['selected', 'accuracy']:.1%}", "留出历史，非未来保证"),
        ("有效验证样本", str(len(r.predictions)), f"其中非重叠窗口 {r.nonoverlap['n']} 个"),
    ]
)
from fund_signal.easy_view import render_evidence, render_plan  # noqa: E402

render_plan(report, allow_positions=True)
a, b = st.columns(2)
if a.button("查看操作策略与持仓金额", key="easy_plan", width="stretch"):
    st.switch_page("plan_app.py")
if b.button("验证往年表现", key="easy_history", width="stretch"):
    st.switch_page("history_app.py")
nav_chart(report["prepared"].nav)
with st.expander("自动选择了什么方案，历史上有多准"):
    render_evidence(report)
with st.expander("数据核验与来源"):
    for note in report["prepared"].notes + report["warnings"]:
        st.write(f"• {note}")
st.caption(
    "这是固定的自动分析流程，无法证明全球最优或未来准确率最高。历史命中率与当期上涨概率不同。"
)
