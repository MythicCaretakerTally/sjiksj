# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""保持原有页面风格，分开展示行情时间、新闻发布时间和统计期。"""

import pandas as pd
import streamlit as st


def render_live(contexts):
    st.subheader("关联板块与全球事件")
    st.caption(
        "行情来自东方财富公开快照；不是基金盘中估值。仅持仓代码与公开名称参与联网，"
        "你的持仓金额和现金不会发送给行情或新闻网站。"
    )
    if not contexts:
        st.info("本批没有可用实时背景。请刷新；原有研究结果仍保留。")
        return
    for code, live in contexts.items():
        label = (
            "暂停新增仓位"
            if live["pause_buy"]
            else (
                "行情待核验，暂停新增"
                if not live.get("buy_check_available", True)
                else "核对背景与证据"
            )
        )
        with st.expander(f"{code} · {label}", expanded=True):
            st.caption(
                f"背景抓取：{live['captured']}｜股票披露截至：{live['holdings_asof'] or '未取得'}"
            )
            quotes = live["sectors"] + live["indexes"]
            if quotes:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "关联板块/指数": q["name"],
                                "涨跌（%）": q["pct"],
                                "成交额（亿元）": q["turnover"] / 1e8,
                                "披露持仓占比": q.get("weight"),
                                "行情时间": q["quote_time"],
                                "状态": q["status"],
                            }
                            for q in quotes
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                    column_config={"披露持仓占比": st.column_config.NumberColumn(format="percent")},
                )
                st.caption(
                    "成交额不是资金净流入，也不等于贸易量；本次未用不明单位的成交股数。"
                    "指数按基金名称明确标识关联，行业按已披露股票所属行业精确匹配，未覆盖部分不猜测。"
                )
            else:
                st.warning("本次未取得可核验关联行情，不显示虚构涨跌或零值。")
            for reason in live["reasons"]:
                st.write("• " + reason)
            st.markdown("**相关事件：原文、发布时间与影响途径**")
            for event in live["events"]:
                st.write(event["title"])
                st.caption(f"{event['scope']}｜{event['source']}｜发布：{event['published']}")
                if event["summary"]:
                    st.write(event["summary"])
                st.write("影响核对：" + event["implication"])
                st.link_button("查看事件原文", event["url"])
            if not live["events"]:
                st.info("本次未取得匹配的近期事件，不代表没有风险。")
            trade = live["trade"]
            if trade:
                st.markdown("**贸易背景（非盘中指标）**")
                st.write(
                    f"统计期 {trade['period']}：出口金额同比 {trade['export_yoy']:+.1f}%，"
                    f"进口金额同比 {trade['import_yoy']:+.1f}%。"
                )
                st.caption(trade["scope"] + " " + trade["implication"])
                st.link_button("查看贸易统计来源", trade["url"])
            with st.expander(f"{code} 覆盖范围与未取得数据"):
                for gap in live["gaps"]:
                    st.write("• " + gap)
    st.caption(
        "当期保护规则：120天内的披露中，单日跌幅至少2%的已匹配行业合计权重达到20%，"
        "或明确关联宽基指数单日跌幅至少2%，暂停新增申购。"
        "规则是保守保护阈值，不是训练出来的最优参数；未证明收益或准确率改善。"
    )
