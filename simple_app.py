"""基金研判 · 简明研究界面。启动：streamlit run app.py"""

from __future__ import annotations

import io
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fund_signal import data as dt
from fund_signal.backtest import build_equity_frame
from fund_signal.config import Config
from fund_signal.research import PERIODS, run_research

st.set_page_config(page_title="基金研判 · Fund Signal Lab", page_icon="◈", layout="wide")
st.markdown(
    """
<style>
.stApp {background:#f6f8fb;color:#152b3c}
.block-container {max-width:1360px;padding-top:2.8rem;padding-bottom:3rem}
h1 {letter-spacing:-1.4px;font-weight:750!important}
h2,h3 {letter-spacing:-.4px}
[data-testid="stSidebar"] {background:#fff;border-right:1px solid #e5ebf0}
[data-testid="stMetric"] {background:white;padding:20px;border:1px solid #e5ebf0;
border-radius:14px;min-height:132px}
[data-testid="stMetricLabel"] {color:#607183}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;font-weight:650}
.eyebrow {font-size:12px;letter-spacing:2px;color:#008779;font-weight:700}
.intro {color:#607183;line-height:1.9;max-width:780px}
.period {padding:22px;background:#fff;border:1px solid #e2e9ef;border-radius:16px;
min-height:190px;box-shadow:0 5px 20px #132d3b05}
.period .number {font-size:34px;font-weight:700;color:#007c70;line-height:1.5}
.period .muted {font-size:13px;color:#63778a;line-height:1.8}
.stButton>button[kind="primary"] {background:#007f73;border-color:#007f73;border-radius:9px}
.stTabs [data-baseweb="tab-list"] {gap:24px;border-bottom:1px solid #dde5ec}
.stTabs [data-baseweb="tab"] {font-size:15px;padding:12px 2px}
@media(max-width:700px){.block-container{padding-top:1.5rem}.period{min-height:160px}}
</style>
""",
    unsafe_allow_html=True,
)


def pct(value):
    return "—" if pd.isna(value) else f"{value:.1%}"


def pp(value):
    return "—" if pd.isna(value) else f"{value * 100:+.1f} 个百分点"


def comparison(result):
    table = result.scores[["accuracy", "balanced_accuracy", "auc", "brier", "n_samples"]].copy()
    table.index = ["本次选中方案", "只猜历史多数方向", "固定旧模型（净化修正版）"]
    table.columns = ["方向命中率", "涨跌均衡命中率", "排序能力 AUC", "概率误差 Brier ↓", "测试样本"]
    return table


def chart(frame, y_title):
    figure = go.Figure()
    for i, col in enumerate(frame):
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[col],
                name=col,
                mode="lines",
                line=dict(color=["#008779", "#8c9eb1", "#d69a40"][i % 3], width=2),
            )
        )
    figure.update_layout(
        template="plotly_white",
        height=330,
        margin=dict(l=12, r=12, t=15, b=5),
        legend=dict(orientation="h", y=1.13),
        yaxis_title=y_title,
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


with st.sidebar:
    st.markdown("### ◈ 基金研判")
    st.caption("FUND SIGNAL · RESEARCH LAB")
    st.divider()
    source = st.radio("数据来源", ["离线体验", "联网获取", "上传净值"], key="source")
    upload = None
    if source == "离线体验":
        code = st.selectbox("基金样例", ["000001", "320007", "161725"])
        st.caption("样例是历史快照，不能作为今天的交易信号。")
    elif source == "联网获取":
        code = st.text_input("六位基金代码", "000001", max_chars=6)
    else:
        code = "000001"
        upload = st.file_uploader("上传 CSV", type=["csv"])
        st.caption("需要 date、nav 两列：日期和单位净值。不上传到外部服务器。")
    with st.expander("研究设置"):
        periods = st.multiselect("独立分析周期", list(PERIODS), default=list(PERIODS))
        cost = st.number_input("单边模拟费率（基点）", 0.0, 1000.0, 15.0, 5.0)
        st.caption("15 基点 = 0.15%。短持赎回费可能更高，请核对基金条款。")
        use_cache = st.checkbox("复用行情缓存", value=False)
        st.caption("不允许从末段测试挑模型或最优阈值。随机种子固定为 42。")
    run = st.button("开始分析", type="primary", use_container_width=True)
    if st.button("清除本次结果", use_container_width=True):
        st.session_state.pop("report", None)
    st.divider()
    st.caption("仅供研究，不是投资建议。\n\n准确率 ≠ 收益率；历史测试 ≠ 未来保证。")

st.markdown('<div class="eyebrow">FUND SIGNAL LAB / 独立改进版</div>', unsafe_allow_html=True)
st.title("把基金信号，看明白。")
st.markdown(
    '<div class="intro">先判断模型是否真的有用，再看短、中、长期的不同信号。'
    "不把上涨概率当收益率，也不把复杂模型当作必然更准。</div>",
    unsafe_allow_html=True,
)
st.write("")

if run:
    try:
        Config(fund_code=code).validate()
        if not periods:
            raise ValueError("请至少选择一个分析周期。")
        progress = st.progress(0.0, text="准备净值与对照数据…")
        benchmark, warning = None, None
        if source == "离线体验":
            nav = dt.load_sample_nav(code)
            benchmark = dt.load_sample_index("sh000300")
        elif source == "上传净值":
            if upload is None:
                raise ValueError("请先选择净值 CSV 文件。")
            nav = pd.read_csv(io.BytesIO(upload.getvalue()))
            if not {"date", "nav"}.issubset(nav):
                raise ValueError("CSV 缺少 date 或 nav 列。")
            nav = nav[["date", "nav"]].copy()
            nav["date"] = pd.to_datetime(nav["date"], errors="raise")
            nav["nav"] = pd.to_numeric(nav["nav"], errors="raise")
            if nav.isna().any().any() or not nav.nav.gt(0).all():
                raise ValueError("净值必须是非空的正数。")
            if nav.date.duplicated().any():
                raise ValueError("发现重复日期，请确认每个日期只保留一条净值。")
            nav = nav.sort_values("date").reset_index(drop=True)
        else:
            nav = dt.fetch_fund_nav(code, use_cache=use_cache)
            try:
                benchmark = dt.fetch_index("sh000300", use_cache=use_cache)
            except Exception:
                warning = "指数未能获取：本次只用基金净值特征，不会偷偷切换为离线样例。"
        if pd.Timestamp(nav.date.max()).normalize() > pd.Timestamp.now().normalize():
            raise ValueError("净值包含未来日期，请先检查数据。")
        results = {}
        for i, name in enumerate(periods):
            progress.progress((i + 0.15) / len(periods), text=f"独立验证{name}模型…")
            results[name] = run_research(nav, benchmark, PERIODS[name], cost_bps=cost)
        st.session_state.report = {
            "results": results,
            "nav": nav,
            "source": source,
            "code": code,
            "warning": warning,
            "cost": cost,
            "created": pd.Timestamp.now().isoformat(),
        }
        progress.progress(1.0, text="分析完成")
    except Exception as err:
        st.session_state.pop("report", None)  # 不把上次结果伪装为本次输出
        st.error(f"本次未完成分析：{err}")

report = st.session_state.get("report")
if not report:
    for col, (name, horizon) in zip(st.columns(3), PERIODS.items(), strict=True):
        with col:
            description = {
                "短期": "关注一周内的方向与交易摩擦",
                "中期": "关注约一个月的趋势延续",
                "长期": "关注约一个季度的方向，非多年资产配置",
            }[name]
            st.markdown(
                f'<div class="period"><b>{name}研究</b><div class="number">{horizon}'
                f'<span style="font-size:15px"> 个交易日</span></div>'
                f'<div class="muted">{description}<br>独立训练 · 独立测试 · 不混用准确率</div></div>',
                unsafe_allow_html=True,
            )
    st.write("")
    st.info("从左侧点击「开始分析」。默认离线体验，无需登录或联网。")
    st.markdown("#### 这一版，先回答三个问题")
    st.markdown(
        "**01 · 比简单猜测更准吗？**　留出最后 20% 的历史，只用前面的数据选方案。\n\n"
        "**02 · 这个数字能信多少？**　给出样本量、时间分段、相关性修正后的差值区间。\n\n"
        "**03 · 按它交易会怎样？**　使用不重叠持有窗口、真实交易日日账和双边模拟费用。"
    )
    st.stop()

nav = report["nav"]
asof = pd.Timestamp(nav.date.max())
age = int((pd.Timestamp.now().normalize() - asof.normalize()).days)
st.caption(
    f"当前结果：{report['code']} · {report['source']} · 净值截至 {asof:%Y-%m-%d} · "
    f"模拟单边费率 {report['cost']:g} 基点 · 生成于 {report['created'][:19]}"
)
st.caption("修改左侧设置后，需要重新点击「开始分析」；以下始终标注本次实际使用的数据和参数。")
if report["source"] == "离线体验":
    st.warning(
        f"这是历史样例，不是实时预测。数据截至 {asof:%Y-%m-%d}，距今 {age} 天；请勿据此下单。"
    )
elif age > 7:
    st.warning(f"净值已过期 {age} 天：当前结果仅用于历史研究，不应当作今天的信号。")
if report["warning"]:
    st.warning(report["warning"])

columns = st.columns(len(report["results"]))
for col, (name, result) in zip(columns, report["results"].items(), strict=True):
    with col:
        st.metric(f"{name} · {result.horizon} 日上涨概率", pct(result.latest_prob))
        st.caption(result.verdict)

chosen = st.radio("查看详细依据", list(report["results"]), horizontal=True, key="detail_period")
result = report["results"][chosen]
conclusion, evidence_tab, simulation, methods = st.tabs(
    ["研判结论", "准确率与依据", "策略模拟", "方法与导出"]
)

with conclusion:
    st.subheader(result.verdict)
    st.write(
        f"预测目标：在 **{result.latest_date:%Y-%m-%d}** 晚形成信号，"
        f"下一个净值交易日成交，随后持有 **{result.horizon} 个净值交易日** 的净值涨跌。"
    )
    st.info(
        f"当前使用：{result.selected.name}。概率处理：{result.calibration}。"
        f"上涨概率 {pct(result.latest_prob)} 不表示会赚 {pct(result.latest_prob)}。"
    )
    if not result.evidence or age > 7 or report["source"] == "离线体验":
        st.write(
            "**当前行动提示：仅观察，不因这个概率单独下单。** "
            "需要新鲜数据、持续的样本外优势以及真实费用核验。"
        )
    else:
        st.write("**当前行动提示：继续做模拟跟踪。** 历史留出段有优势不等于已通过未来实盘验证。")
    a, b, c = st.columns(3)
    a.metric("末段测试命中率", pct(result.scores.loc["selected", "accuracy"]))
    b.metric("简单基线命中率", pct(result.scores.loc["baseline", "accuracy"]))
    c.metric("测试样本数", f"{len(result.predictions):,}")
    st.markdown("#### 怎么理解")
    st.write(
        "命中率描述方向，不描述涨跌幅。猜对很多次仍可能因一次大跌或频繁交易而亏损。"
        "若保守基线胜出，说明目前的价格和市场特征没有证明复杂模型更好，不代表存在买入机会。"
    )
    st.plotly_chart(
        chart(nav.set_index("date")[["nav"]].rename(columns={"nav": "单位净值"}), "基金单位净值"),
        use_container_width=True,
    )

with evidence_tab:
    st.subheader("同一段历史，三种方法正面对照")
    st.caption(
        f"末段测试：{result.predictions.index[0]:%Y-%m-%d} 至 "
        f"{result.predictions.index[-1]:%Y-%m-%d}（信号日期）。分类阈值统一为 50%，"
        "所有方向预测都计入准确率，覆盖率 100%；不是只挑有把握的样本。"
    )
    st.dataframe(
        comparison(result).style.format(
            {
                "方向命中率": "{:.1%}",
                "涨跌均衡命中率": "{:.1%}",
                "排序能力 AUC": "{:.3f}",
                "概率误差 Brier ↓": "{:.4f}",
                "测试样本": "{:.0f}",
            }
        ),
        use_container_width=True,
    )
    lo, hi = result.edge_interval
    st.write(
        f"**相对简单基线的命中率差：** "
        f"{pp(result.scores.loc['selected', 'accuracy'] - result.scores.loc['baseline', 'accuracy'])}。"
        f"成块重抽样 95% 差值区间：**{pp(lo)} 至 {pp(hi)}**。"
    )
    st.caption(
        "区间跨过 0，不能排除没有优势；没有跨 0 也不等于保证未来有效。"
        "按至少 20 日或持有期长度成块抽样，仅是近似的历史不确定性诊断。"
    )
    st.write(
        f"**减少标签重叠后的对照：** 每 {result.horizon} 个交易日取一条，共 "
        f"{result.nonoverlap['n']} 条；模型命中 {pct(result.nonoverlap['accuracy'])}，"
        f"基线命中 {pct(result.nonoverlap['baseline_accuracy'])}。"
    )
    st.plotly_chart(
        chart(
            result.folds.set_index("测试起点")[["accuracy", "baseline_accuracy"]].rename(
                columns={"accuracy": "模型分段命中率", "baseline_accuracy": "基线分段命中率"}
            ),
            "方向命中率",
        ),
        use_container_width=True,
    )
    with st.expander("逐段测试明细"):
        st.dataframe(result.folds, use_container_width=True, hide_index=True)
    st.caption(
        "固定旧模型同样经过时序净化，使用原来的浅层树与 isotonic 校准。"
        "这是统一口径的对照，不是把旧版存在重复计息的收益拿来比较。"
    )

with simulation:
    st.subheader(f"{chosen}策略 · 每 {result.horizon} 日才重新决策")
    st.write(
        f"模拟规则预先固定：概率不低于 **{pct(result.threshold)}** 才持有，否则持有现金；"
        f"T+1 成交，每 {result.horizon} 个净值交易日重新决策，同方向连续持有。"
        "分类准确率用 50% 阈值，和这里的交易门槛不是同一个指标。"
    )
    st.warning(
        "下图只是机械规则的历史模拟，不是操作建议。单位净值未做分红复权；"
        "未模拟赎回到账、最低持有期和差异化申赎费。短期赎回费可能明显高于本次设置。"
    )
    metrics = result.backtest.strategy_metrics
    a, b, c = st.columns(3)
    a.metric("模拟策略累计", pct(metrics["total_return"]))
    b.metric("同期持有毛收益", pct(result.backtest.benchmark_metrics["total_return"]))
    c.metric("模拟最大回撤", pct(metrics["max_drawdown"]))
    st.plotly_chart(
        chart(build_equity_frame(result.backtest), "账户净值（起始本金=1）"),
        use_container_width=True,
    )
    st.caption(
        f"策略含首尾交易费用；持有基准未扣费。账本实际区间 "
        f"{result.backtest.daily.index[0]:%Y-%m-%d} 至 "
        f"{result.backtest.daily.index[-1]:%Y-%m-%d}。"
        f"持仓日占比 {pct(result.backtest.exposure)}，"
        f"仓位变动 {metrics['n_trades']} 次；最后已平仓，不计退出之后的行情。"
    )
    with st.expander("查看绩效对照"):
        st.dataframe(result.backtest.summary(), use_container_width=True)

with methods:
    st.subheader("如何避免“越调越准”的错觉")
    st.markdown(
        "1. 前 80% 内做三段滚动验证，**按概率误差 Brier 选方案**，不是按测试准确率挑冠军。\n"
        "2. 最后 20% 留作对照，每 63 个净值交易日按既定规则重训，已发生的标签才可使用。\n"
        "3. 外层测试和内部校准均留出相应持有期的隔离区。最新预测复用相同校准流程。\n"
        "4. 这是历史末段测试，不是真正未来封存。更换候选、看过结果后再调参，会降低独立性。"
    )
    st.caption(
        f"模型选择所用数据截止 {result.development_end:%Y-%m-%d}；"
        "近三年窗口按 756 个净值交易日近似，全部候选在看末段答案前固定。"
    )
    st.dataframe(
        result.selection.rename(columns={"brier": "开发段概率误差 ↓", "accuracy": "开发段命中率"}),
        use_container_width=True,
        hide_index=True,
    )
    if not result.importance.empty:
        with st.expander("模型关注哪些特征"):
            st.bar_chart(result.importance.head(8))
            st.caption("这是模型权重/重要性，不是上涨原因，也不是因果解释。")
    else:
        st.caption("本次选中历史频率基线，不生成虚构的特征解释。")
    payload = {
        "created": report["created"],
        "source": report["source"],
        "code": report["code"],
        "data_asof": asof.isoformat(),
        "horizon": result.horizon,
        "model": result.selected.key,
        "seed": 42,
        "holdout_fraction": 0.2,
        "retrain_every": 63,
        "cost_bps": report["cost"],
        "trade_threshold": result.threshold,
        "calibration": result.calibration,
        "latest_prob": result.latest_prob,
        "latest_date": str(result.latest_date),
        "accuracy_difference_interval": result.edge_interval,
        "scores": result.scores.to_dict(orient="index"),
        "nonoverlap": result.nonoverlap,
    }
    st.download_button(
        "下载本次参数与指标",
        json.dumps(payload, ensure_ascii=False, indent=2),
        file_name=f"research_{chosen}.json",
        mime="application/json",
    )
    st.download_button(
        "下载末段逐日预测",
        result.predictions.to_csv().encode("utf-8-sig"),
        file_name=f"predictions_{result.horizon}d.csv",
        mime="text/csv",
    )
    st.download_button(
        "下载策略逐日账本",
        result.backtest.daily.to_csv().encode("utf-8-sig"),
        file_name=f"ledger_{result.horizon}d.csv",
        mime="text/csv",
    )
