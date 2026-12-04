"""完整工作台保持默认；简易分析及历年验证仅为附加页面。"""

import streamlit as st

page = st.navigation(
    [
        st.Page("advanced_app.py", title="完整工作台 · 参数与回测", default=True),
        st.Page("easy_app.py", title="简易分析 · 代码与天数", url_path="easy"),
        st.Page("plan_app.py", title="操作策略 · 持仓与条件", url_path="plan"),
        st.Page("portfolio_app.py", title="持仓诊断与选基 · 资金与方案", url_path="portfolio"),
        st.Page("history_app.py", title="历年验证 · 收益与准确率", url_path="history"),
        st.Page("strategy_app.py", title="长短期增强策略 · 结论与仓位", url_path="strategies"),
        st.Page("simple_app.py", title="多周期研究 · 简明对照", url_path="research"),
    ]
)
page.run()
