# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""独立逐年验证页，自动复用简易分析取得的数据。"""

import pandas as pd
import streamlit as st

from fund_signal.annual_validation import validate_year
from ui_kit import empty_state, fact_cards, section_label, shell

st.set_page_config(page_title="历年验证", page_icon="📊", layout="wide")
shell("历年验证", "03")
st.title("历年验证")
st.write("让策略回到过去，看看它在不同年份究竟表现如何。")
report = st.session_state.get("easy_report")
if not report:
    empty_state(
        "先选择一只基金，再检验历史", "从简易分析带入净值与预测天数，逐年查看命中率、收益和回撤。"
    )
    if st.button("去简易分析", type="primary"):
        st.switch_page("easy_app.py")
    st.stop()
st.subheader(f"{report['profile']['name']} · {report['horizon']}交易日")
st.write(
    "每年开始前自动选方案，年内每63个有效特征日重新训练；仅使用预测前已经到期的标签。"
    "每年账户重新从1开始，只交易当年可以完整退出的窗口，显示真实起止日。"
)
st.caption(
    "历史成绩会随数据、基金和周期变化，不宣称永远最优。当前A股环境拦截未重放进历史账本。"
    "研究过的历史不是全新独立验证；统一单边15基点未涵盖短赎费分档。"
)
last = min(pd.Timestamp.now().year - 1, report["prepared"].nav.date.max().year)
first = int(report["prepared"].nav.date.min().year)
years = list(range(first, last + 1))
if not years:
    st.info("当前数据尚无已结束的年份。")
    st.stop()
section_label("01", "选择验证区间", "每一年都只用此前可知的数据，亏损和无交易年份同样保留。")
selected = st.multiselect(
    "验证年份",
    years,
    default=years[-5:],
    key="easy_years",
)
key = (report["code"], report["horizon"], report["captured"], tuple(selected))
if st.button("开始历年验证", type="primary", key="easy_validate"):
    st.session_state.pop("easy_annual", None)
    if not selected:
        st.error("至少选择一个年份。")
    else:
        try:
            output = []
            progress = st.progress(0)
            for i, year in enumerate(sorted(selected)):
                with st.spinner(f"正在验证{year}年…"):
                    output.append(
                        validate_year(
                            report["prepared"].nav,
                            report["benchmark"],
                            year=year,
                            horizon=report["horizon"],
                            objective="accuracy",
                        )
                    )
                progress.progress((i + 1) / len(selected))
            st.session_state.easy_annual = {"key": key, "results": output}
        except Exception as err:
            st.error(f"验证未完成：{err}")
annual = st.session_state.get("easy_annual")
if not annual or annual["key"] != key:
    st.info("点击开始后显示各年结果；数据或年份改变后需重新验证。")
    st.stop()
table = pd.DataFrame([r.summary for r in annual["results"]])
labels = {
    "year": "年份",
    "horizon": "预测天数",
    "status": "状态",
    "reason": "说明",
    "model": "年初选中方案",
    "start": "实际起点",
    "end": "实际终点",
    "selected_accuracy": "模型命中率",
    "baseline_accuracy": "基线命中率",
    "reference_accuracy": "固定旧模型命中率",
    "strategy_return": "扣费策略收益",
    "strategy_drawdown": "策略最大回撤",
    "full_hold_return": "扣费全仓持有",
    "cap_hold_return": "扣费同上限持有",
    "trades": "成交次数",
}
valid = table.loc[table.status.isin(["ok", "partial"])]
if not valid.empty:
    active = valid.loc[valid.trades > 0]
    fact_cards(
        [
            ("可评价年份", f"{len(valid)} 年", "实际共同窗口，不等于完整全年"),
            ("发生亏损", f"{int((valid.strategy_return < 0).sum())} 年", "扣除模拟交易成本"),
            ("发生交易", f"{len(active)} 年", "零成交不代表预测正确"),
            (
                "跑赢同上限持有",
                f"{int((valid.strategy_return > valid.cap_hold_return).sum())} 年",
                "比较同日期的持有策略",
            ),
        ]
    )
    section_label("02", "逐年对照", "同时比较方向判断、账户收益与承受的回撤。")
columns = [k for k in labels if k in table]
shown = table[columns].rename(columns=labels)
percent_columns = [
    labels[k]
    for k in (
        "selected_accuracy",
        "baseline_accuracy",
        "reference_accuracy",
        "strategy_return",
        "strategy_drawdown",
        "full_hold_return",
        "cap_hold_return",
    )
    if k in table
]
st.dataframe(
    shown.style.format(dict.fromkeys(percent_columns, "{:.1%}"), na_rep="—"),
    width="stretch",
    hide_index=True,
)
if not valid.empty:
    st.write(
        f"可评价{len(valid)}年，亏损{int((valid.strategy_return < 0).sum())}年，"
        f"有成交{len(active)}年；"
        f"严格跑赢同上限持有{int((valid.strategy_return > valid.cap_hold_return).sum())}年。"
        "零成交不代表预测正确，局部年份不代表完整全年收益，不据此自动升级当前建议。"
    )
st.download_button(
    "下载历年汇总",
    table.to_csv(index=False).encode("utf-8-sig"),
    f"{report['code']}_{report['horizon']}d_years.csv",
)
for result in annual["results"]:
    if result.predictions.empty:
        continue
    year = result.summary["year"]
    with st.expander(f"{year}年：训练边界、预测与账本"):
        st.dataframe(result.folds, width="stretch")
        st.dataframe(result.selection, width="stretch")
        st.line_chart(result.ledger.daily[["equity", "benchmark_equity"]])
        st.download_button(
            "下载全部预测",
            result.predictions.to_csv().encode("utf-8-sig"),
            f"{year}_predictions.csv",
            key=f"year_pred_{year}",
        )
        st.download_button(
            "下载全部账本",
            result.ledger.daily.to_csv().encode("utf-8-sig"),
            f"{year}_ledger.csv",
            key=f"year_ledger_{year}",
        )
