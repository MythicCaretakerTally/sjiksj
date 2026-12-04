import streamlit as st

from fund_signal.easy_view import render_evidence, render_plan
from ui_kit import empty_state, shell

st.set_page_config(page_title="操作策略", page_icon="📋", layout="wide")
shell("操作策略", "02")
st.title("操作策略")
st.write("把分析落到行动：看清条件，安排仓位，知道何时需要重新判断。")
report = st.session_state.get("easy_report")
if not report:
    empty_state(
        "还没有分析中的基金",
        "请先到「简易分析」输入基金代码，分析结果会自动带到这里，无需重复设置。",
    )
    if st.button("去简易分析", type="primary"):
        st.switch_page("easy_app.py")
    st.stop()
st.subheader(f"{report['profile']['name']} · {report['horizon']}交易日")
render_plan(report, allow_positions=True)
with st.expander("查看策略验证依据"):
    render_evidence(report)
st.info(
    "要看短期、中期或更长期，在简易分析修改天数重新运行；原三周期并排功能仍在长短期增强策略页。"
)
