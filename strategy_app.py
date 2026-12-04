# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""附加增强页：不替换完整工作台或首轮研究。"""

from __future__ import annotations

import io
from dataclasses import asdict

import pandas as pd
import streamlit as st

from fund_signal import data as dt
from fund_signal.config import Config
from fund_signal.decision import build_plan, plan_markdown
from fund_signal.market_context import market_context
from fund_signal.nav_quality import prepare_nav
from fund_signal.online_data import fetch_market_history, fetch_prepared_nav
from fund_signal.research import PERIODS, run_research
from fund_signal.strategy import POLICIES, latest_action, policy_state, simulate_policy
from ui_kit import shell

st.set_page_config(page_title="长短期增强策略", page_icon="📅", layout="wide")
shell("多周期策略", "04")
st.title("长短期策略 · 先看结论，再看依据")
st.caption("原参数和全部结果页保留｜联网复权核验＋A股环境检查＋分周期操作计划")

with st.sidebar:
    st.subheader("增强策略设置")
    source = st.radio("增强数据来源", ["离线体验", "联网获取", "上传净值"], key="v2_source")
    upload = None
    if source == "离线体验":
        code = st.selectbox("基金样例", ["000001", "320007", "161725"], key="v2_code")
    elif source == "联网获取":
        code = st.text_input("基金代码", "000001", key="v2_online_code")
    else:
        code = "上传数据"
        upload = st.file_uploader("净值CSV", type="csv", key="v2_upload")
    periods = st.multiselect("策略周期", list(PERIODS), default=list(PERIODS), key="v2_periods")
    cost = st.number_input("模拟单边费率（基点）", 0.0, 1000.0, 15.0, 5.0, key="v2_cost")
    capital = st.number_input("组合总资产（元）", 1.0, 1e9, 10000.0, key="v2_capital")
    current = st.slider("该基金当前占组合仓位（%）", 0, 100, 0, key="v2_current") / 100
    limit = st.slider("你设定的该基金仓位上限（%）", 0, 100, 30, key="v3_limit") / 100
    max_step = st.slider("每次最多调整组合仓位（百分点）", 1, 30, 5, key="v3_step") / 100
    equity_fund = st.selectbox(
        "基金投资范围",
        ["暂未确认 / 非A股（市场环境仅展示）", "A股股票 / 偏股基金（检查新增仓位）"],
        key="v4_equity",
    ).startswith("A股")
    st.caption("请按基金合同确认投资范围；债券、货币、海外基金不套用A股加仓检查。")
    st.caption("仓位上限由你按资金需求设定；每次调整幅度只用于当前计划，不改变历史回测。")
    run = st.button("运行长短期增强分析", type="primary", key="v2_run")
    if st.button("清除增强结果", key="v2_clear"):
        st.session_state.pop("v2_report", None)

with st.expander("数据格式与复权说明（原净值接口不变）"):
    st.markdown(
        "必需列：`date,nav`。可额外提供 **adjusted_nav**（分红再投资复权净值），或同时提供 "
        "**cash_dividend,split_ratio**（除息日每旧份现金分红、新份/旧份拆分比例；普通日填0、1）。"
        "不能用累计净值替代复权净值。同日分红与拆分口径不明确时拒绝猜测。"
    )
    st.warning(
        "联网会核对源站分红/拆分表与净值事件标记，按每份口径前向复权；"
        "核验失败则保留单位净值并提示原因。离线两列样例仍未复权。"
        "上传者须保证事件完整性；同源核对不是独立数据认证。"
    )
    st.download_button(
        "下载事件格式示例",
        "date,nav,cash_dividend,split_ratio\n2020-01-02,1,0,1\n2020-01-03,0.9,0.1,1\n",
        "nav-events-template.csv",
    )

for col, (name, horizon) in zip(st.columns(3), PERIODS.items(), strict=True):
    with col:
        st.subheader(f"{name} · {horizon}交易日")
        st.write(POLICIES[horizon].description)
st.info(
    "概率在40%～50%附近，不代表必须猜涨跌并下单。这里同时展示方向倾向、证据、扣费表现和操作结论。"
    "长期为约一季度，不是多年资产配置。规则预先固定，尚未优化验证。"
)

request = (source, code, tuple(periods), cost, upload.getvalue() if upload is not None else None)
if run:
    st.session_state.pop("v2_report", None)
    try:
        if not periods:
            raise ValueError("至少选择一个策略周期。")
        warning = None
        with st.spinner("独立训练各周期并核算真实份额账本，请稍候…"):
            benchmark = None
            market_histories, market_warnings = {}, []
            if source == "离线体验":
                raw, benchmark = dt.load_sample_nav(code), dt.load_sample_index("sh000300")
                market_histories = {"沪深300（历史样例）": benchmark}
                prepared = prepare_nav(raw)
            elif source == "上传净值":
                if upload is None:
                    raise ValueError("请先上传CSV。")
                raw = pd.read_csv(io.BytesIO(upload.getvalue()))
                prepared = prepare_nav(raw)
            else:
                Config(fund_code=code).validate()
                prepared = fetch_prepared_nav(code)
                market_histories, market_warnings = fetch_market_history()
                benchmark = market_histories.get("沪深300")
                if benchmark is None:
                    warning = "沪深300获取失败：模型仅使用基金净值，其余可用指数用于环境解释。"
            results = {}
            for name in periods:
                horizon = PERIODS[name]
                result = run_research(
                    prepared.nav, benchmark, horizon, cost_bps=cost, feature_profile="period"
                )
                states = policy_state(prepared.nav, horizon)
                ledger = simulate_policy(
                    result.predictions.selected,
                    prepared.nav,
                    states,
                    horizon,
                    cost_bps=cost,
                    model_enabled=result.selected.model_type != "prior",
                )
                results[name] = (result, states, ledger)
        st.session_state.v2_report = dict(
            request=request,
            prepared=prepared,
            results=results,
            warning=warning,
            cost=cost,
            code=code,
            market_histories=market_histories,
            market_warnings=market_warnings,
        )
    except Exception as err:
        st.error(f"分析未完成：{err}")

report = st.session_state.get("v2_report")
if not report:
    st.info("点击左侧「运行长短期增强分析」。不会修改原项目，也不会自动下单。")
    st.stop()
if report["request"] != request:
    st.warning("数据或研究设置已改变，旧结果已隐藏，请重新运行。金额与当前仓位变化无需重训。")
    st.stop()
prepared = report["prepared"]
st.subheader(f"{report['code']} · 数据截至 {prepared.nav.date.max().date()}")
if report["warning"]:
    st.warning(report["warning"])
for note in prepared.notes:
    st.caption(note)
st.warning(
    "数据超过7个自然日未更新时不产生当期买卖金额。反复研究过的历史测试不能再当成全新独立验证；"
    "还需要未见过的新数据跟踪。统一费率未模拟短赎费、到账冻结、限购和分红再投资确认延迟。"
)

st.subheader("先看操作计划")
context = market_context(
    report.get("market_histories", {}),
    asof=prepared.nav.date.max(),
)
with st.expander(f"A股市场环境：{context['label']}", expanded=True):
    st.write(context["explanation"])
    st.caption(
        "当前覆盖沪深300、中证500、创业板指的日线；"
        "尚未包含全市场广度、估值、基金持仓穿透或新闻，不称为全数据分析。"
    )
    if context["rows"]:
        st.dataframe(pd.DataFrame(context["rows"]), width="stretch")
    for message in report.get("market_warnings", []) + context["warnings"]:
        st.caption(message)
    if not equity_fund:
        st.caption("尚未选择A股偏股基金，市场信息只作展示，不改变操作计划。")
focus = st.radio(
    "选择本次执行周期（其他周期只作对照，不叠加下单）",
    list(report["results"]),
    horizontal=True,
    key="v3_focus",
)
plans = {}
for name, (r, _states, ledger) in report["results"].items():
    sm, bm = ledger.strategy_metrics, ledger.benchmark_metrics
    net_edge = (
        sm["total_return"] > bm["total_return"]
        and sm["n_trades"] >= 10
        and sm["max_drawdown"] >= bm["max_drawdown"]
    )
    plans[name] = build_plan(
        nav=prepared.nav,
        prob=r.latest_prob,
        horizon=r.horizon,
        current_weight=current,
        capital=capital,
        limit=limit,
        max_step=max_step,
        adjusted=prepared.adjusted,
        evidence=r.evidence,
        net_edge=net_edge,
        latest_date=r.latest_date,
        market=context,
        equity_fund=equity_fund,
    )
plan = plans[focus]
with st.container(border=True):
    st.subheader(f"{focus}：{plan['headline']}")
    st.write(f"**现在怎么做：** {plan['today']}")
    st.write(f"**为什么：** {plan['market']}")
    st.write(f"**方向判断：** {plan['direction']}。上涨概率不等于这次一定上涨。")
    st.write(f"**A股环境：** {plan['market_context']}")
    for reason in plan["why"]:
        st.write(f"• {reason}")
    if plan["risk_excess_amount"] > 0:
        st.write(
            f"相对自设上限超出约{plan['risk_excess_amount']:,.0f}元；"
            "这是仓位约束计算，不是预测将会下跌。数据过期时先更新再形成调整金额。"
        )
    pos = plan["position"]
    if pos["target"] is not None:
        st.write(
            f"**仓位安排：**最终目标{pos['target']:.1%}，首笔后{pos['next_weight']:.1%}。"
            f"依据：{pos['basis']}。"
        )
    st.write(f"**何时加仓：** {plan['entry_condition']}")
    st.write(f"**何时减仓：** {plan['exit_condition']}")
    st.write(f"**什么情况需要改变判断：** {plan['invalidates']}")
    st.caption(plan["review"])

st.subheader("短中长期分别怎么应对")
for name, other in plans.items():
    with st.expander(f"{name}：{other['headline']}", expanded=False):
        st.markdown(plan_markdown(name, other))
st.download_button(
    "下载本次操作计划",
    (
        f"# {report['code']} 操作计划\n\n数据截至{prepared.nav.date.max().date()}，"
        f"本次执行周期：{focus}。其他周期为对照，不叠加执行。\n\n"
        + "\n\n".join(plan_markdown(name, p) for name, p in plans.items())
    ).encode("utf-8-sig"),
    "fund-operation-plan.md",
    key="v3_download_plan",
)
st.subheader("预测与回测依据")
st.caption("下方原模型研究仓位未套用你本次设定的上限和单笔幅度；实际计划以页面上方所选周期为准。")
summary, directions = [], []
for name, (r, states, ledger) in report["results"].items():
    sm, bm = ledger.strategy_metrics, ledger.benchmark_metrics
    net_edge = (
        sm["total_return"] > bm["total_return"]
        and sm["n_trades"] >= 10
        and sm["max_drawdown"] >= bm["max_drawdown"]
    )
    action = latest_action(
        prob=r.latest_prob,
        row=states.loc[r.latest_date],
        horizon=r.horizon,
        current_weight=current,
        adjusted=prepared.adjusted,
        evidence=r.evidence,
        net_edge=net_edge,
        latest_date=r.latest_date,
    )
    directions.append(r.latest_prob >= 0.5)
    summary.append(
        {
            "周期": name,
            "上涨概率": r.latest_prob,
            "操作结论": plans[name]["headline"],
            "测试命中率": r.scores.loc["selected", "accuracy"],
            "固定旧模型命中率": r.scores.loc["reference", "accuracy"],
            "扣费策略累计": sm["total_return"],
            "扣费持有累计": bm["total_return"],
            "策略最大回撤": sm["max_drawdown"],
            "成交次数（含末日退出）": sm["n_trades"],
        }
    )
    with st.container(border=True):
        st.subheader(f"{name} · {r.horizon}日研究诊断")
        a, b, c, d = st.columns(4)
        a.metric("上涨概率（不是历史准确率）", f"{r.latest_prob:.1%}")
        b.metric("扣费策略累计收益", f"{sm['total_return']:.1%}")
        c.metric("扣费买入持有收益", f"{bm['total_return']:.1%}")
        d.metric("策略最大回撤", f"{sm['max_drawdown']:.1%}")
        st.write(
            f"方向判断：{plans[name]['direction']}，不等于有充分操作依据。选中模型：{r.selected.name}。"
        )
        for reason in action["reasons"]:
            st.write(f"• {reason}")
        st.write(action["explanation"])
        if action["target"] is not None:
            target = action["target"]
            st.write(
                f"原研究规则目标仓位 {target:.1%}。此处未应用你的仓位上限及分批幅度，"
                "实际计划请看上方所选执行周期。"
            )
        else:
            st.write("**本次不输出目标仓位或买卖金额。无法验证模型不等于建议清仓。**")
        st.caption(action["triggers"])
        with st.expander(f"{name}：准确率、规则、净值曲线与逐笔账本"):
            st.write(
                "增强方案、简单基线、固定旧模型使用相同测试日期；旧模型仍只用原特征。"
                "各周期起点可能不同，不直接横比累计收益。所有日期都计分，不只挑高置信子集。"
            )
            st.dataframe(r.scores, width="stretch")
            st.write(
                f"命中率相对基线的成块区间：[{r.edge_interval[0]:+.1%}, {r.edge_interval[1]:+.1%}]；"
                f"非重叠样本 {r.nonoverlap['n']} 个；优势诊断：{'通过' if r.evidence else '未通过'}；"
                f"成交 {sm['n_trades']} 次。诊断来自整个历史测试，仅用于当期建议，没有反向过滤历史交易。"
            )
            st.json(asdict(POLICIES[r.horizon]))
            st.line_chart(
                ledger.daily[["equity", "benchmark_equity"]].rename(
                    columns={"equity": "扣费策略", "benchmark_equity": "扣费持有"}
                )
            )
            st.dataframe(ledger.daily.tail(30), width="stretch")
            st.download_button(
                f"下载{name}完整账本",
                ledger.daily.to_csv().encode("utf-8-sig"),
                f"{report['code']}_{r.horizon}d_ledger_v2.csv",
                key=f"v2_ledger_{name}",
            )
            st.download_button(
                f"下载{name}全部预测",
                r.predictions.to_csv().encode("utf-8-sig"),
                f"{report['code']}_{r.horizon}d_predictions_v2.csv",
                key=f"v2_pred_{name}",
            )
            st.download_button(
                f"下载{name}开发段选型评分",
                r.selection.to_csv(index=False).encode("utf-8-sig"),
                f"{report['code']}_{r.horizon}d_selection_v2.csv",
                key=f"v2_selection_{name}",
            )
if len(set(directions)) > 1:
    st.warning(
        "各周期方向存在分歧：不能平均成一个概率或同时执行互相冲突的加减仓方案；先确定资金的实际使用期限。"
    )
st.subheader("三周期并排对照")
st.dataframe(pd.DataFrame(summary), width="stretch")
st.download_button(
    "下载本次对照表",
    pd.DataFrame(summary).to_csv(index=False).encode("utf-8-sig"),
    "period-strategies-v2.csv",
)
st.download_button(
    "下载实际建模净值", prepared.nav.to_csv(index=False).encode("utf-8-sig"), "model-nav-v2.csv"
)
st.caption(
    "旧版完整参数和十个结果页在左侧「完整工作台」；首轮研究仍在「多周期研究」。本页没有删除它们。"
)
