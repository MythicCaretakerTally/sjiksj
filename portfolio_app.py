# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""独立的组合诊断入口，保留原工作台和全部参数。"""

import time

import pandas as pd
import streamlit as st

from fund_signal.easy_service import analyze_code
from fund_signal.live_service import collect_live
from fund_signal.live_view import render_live
from fund_signal.portfolio import (
    build_portfolio,
    correlation_table,
    parse_positions,
    parse_watchlist,
    portfolio_markdown,
)
from fund_signal.portfolio_service import collect_reports
from ui_kit import empty_state, fact_cards, section_label, shell, status_card

st.set_page_config(page_title="持仓诊断与选基", page_icon="🧭", layout="wide")
shell("持仓诊断与选基", "07")
st.title("让每一笔资金，都有下一步")
st.write("填写已有持仓与可用现金，一起检查组合、研究候选基金，再给出本批金额和复查计划。")
st.caption("按需联网更新 · 已公布净值＋关联行情＋事件核对 · 不自动交易")


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def public_research(code, horizon, refresh_bucket):
    """缓存公开研究，不接收个人市值、现金或持仓清单。"""
    return analyze_code(code, horizon)


@st.cache_data(ttl=120, max_entries=16, show_spinner=False)
def public_live(profiles, refresh_bucket):
    """与研究分开缓存，刷新行情不重新训练；不缓存持仓金额。"""
    return collect_live(profiles)


with st.form("portfolio_form"):
    section_label("01", "你的持仓与资金", "填写当前市值，不是累计投入或份额；空仓可只填写现金。")
    left, right = st.columns([3, 2])
    positions_text = left.text_area(
        "持有基金：每行一个代码和当前市值（元）",
        placeholder="000001 5000\n161725 3000",
        help="用空格或逗号分开；同一代码重复填写会合并，最多8只不同基金。",
        key="pf_positions",
        height=130,
    )
    cash = right.number_input(
        "当前可用现金（元）",
        min_value=0.0,
        max_value=1e10,
        value=0.0,
        step=100.0,
        key="pf_cash",
        help="只填写已经到账且可以用于投资的现金，不包含待到账赎回款。",
    )
    horizon = int(
        right.number_input(
            "研究期限（净值交易日）",
            1,
            252,
            20,
            key="pf_horizon",
            help="5日约一周、20日约一个月、60日约一季度；这是研究期限，不是承诺持有多久会赚钱。",
        )
    )
    a, b = st.columns(2)
    watch_text = a.text_input(
        "想比较的基金代码（可不填）",
        placeholder="例如 110022, 320007",
        key="pf_watch",
    )
    auto = b.checkbox("自动加入宽基候选一起研究", value=True, key="pf_auto")
    near_term = b.checkbox("这笔资金在未来3个月内需要使用", key="pf_near")
    with st.expander("资金安排：默认均衡，可按自己的计划调整", expanded=False):
        st.caption("这是你自设的资金约束，不是算法参数，也不是风险承受能力测评。")
        c1, c2 = st.columns(2)
        limit = c1.slider("单只基金最多占总资产（%）", 5, 100, 30, key="pf_limit") / 100
        reserve = c2.slider("至少保留的现金占比（%）", 0, 100, 20, key="pf_reserve") / 100
        step = c1.slider("单只本批最多调整（总资产百分点）", 1, 20, 5, key="pf_step") / 100
        fee = (
            c2.number_input(
                "申购费用预算预留（%）",
                0.0,
                10.0,
                1.5,
                step=0.1,
                key="pf_fee",
                help="仅用于预留可用现金，实际费率、赎回费和最低申购额请到交易平台核对。",
            )
            / 100
        )
    force = st.checkbox("本次强制联网重算（不复用15分钟内的公开研究）", key="pf_force")
    submit = st.form_submit_button(
        "分析持仓，生成下一步方案",
        type="primary",
        key="pf_run",
        width="stretch",
    )
st.caption(
    "自动候选在沪深300、中证500、创业板普通A类联接基金中各取代码最小的一只代表。"
    "代码顺序只为可复现，不代表收益排名或产品推荐；可关闭自动候选，自填观察名单。"
)
if submit:
    st.session_state.pop("portfolio_result", None)
    try:
        positions, watchlist = parse_positions(positions_text), parse_watchlist(watch_text)
        if sum(positions.values()) + cash <= 0:
            raise ValueError("请先填写持仓市值或可用现金，总资产须大于零。")
        if len(set(positions) | set(watchlist)) > 8:
            raise ValueError("持仓与观察名单合计最多8只不同基金。")
        bar = st.progress(0, text="正在核验候选范围…")

        def progress(index, count, code):
            bar.progress(
                index / max(count, 1),
                text=f"正在研究 {code} · {index + 1}/{count}，首次逐只训练可能需要数分钟"
                if code
                else "本批研究已完成",
            )

        # 强制刷新只绕过本次研究的缓存，不清空其他页面或其他用户缓存。
        analyzer = (
            analyze_code
            if force
            else (lambda code, days: public_research(code, days, int(time.time() // 900)))
        )
        reports, errors, warnings, catalogue = collect_reports(
            positions,
            watchlist,
            horizon,
            auto=auto,
            analyze=analyzer,
            progress=progress,
        )
        bar.progress(1.0, text="研究完成，正在核验关联板块、事件和贸易背景…")
        profiles = {code: report["profile"] for code, report in reports.items()}
        live_contexts = (
            collect_live(profiles) if force else public_live(profiles, int(time.time() // 120))
        )
        result = build_portfolio(
            positions,
            cash,
            reports,
            errors=errors,
            limit=limit,
            reserve=reserve,
            step=step,
            fee_rate=fee,
            near_term=near_term,
            live_contexts=live_contexts,
        )
        result.update(
            reports=reports,
            warnings=warnings,
            catalogue=catalogue,
            horizon=horizon,
            correlations=correlation_table(positions, reports),
            inputs=dict(
                positions=positions,
                cash=cash,
                limit=limit,
                reserve=reserve,
                step=step,
                fee_rate=fee,
                near_term=near_term,
            ),
        )
        st.session_state.portfolio_result = result
        bar.empty()
    except Exception as err:
        st.error(f"本次未能生成方案：{err}")

result = st.session_state.get("portfolio_result")
if result is None:
    empty_state(
        "先看组合，再做决定",
        "输入基金代码、市值和已到账现金。这里会显示加仓、减仓或不动，以及每只基金的理由。"
        "没有足够证据时，方案会保留现金，不强行推荐。",
    )
    st.stop()

if "inputs" in result and st.button("仅刷新行情与事件（不重新训练模型）", key="pf_refresh_live"):
    with st.spinner("正在刷新公开背景，并按原输入重新核对本批金额…"):
        try:
            profiles = {code: report["profile"] for code, report in result["reports"].items()}
            contexts = collect_live(profiles)
            inputs = result["inputs"]
            refreshed = build_portfolio(
                **inputs,
                reports=result["reports"],
                errors=dict.fromkeys(result["failed"], "上次研究未完成，请重新分析"),
                live_contexts=contexts,
            )
            result.update(refreshed)
            st.session_state.portfolio_result = result
        except Exception:
            st.error("本次背景刷新失败，保留旧方案；请核对旧方案的时间，不要当作最新指令。")

section_label("02", "本批资金安排", "金额是分批计划，执行前还需核对交易平台的申赎限制和费用。")
has_changes = result["buy"] > 0 or result["sell"] > 0
status_card(
    "先分批调整，留足现金" if has_changes else "本批不动，保留资金等依据",
    f"拟加仓 {result['buy']:,.2f} 元，拟减仓 {result['sell']:,.2f} 元。"
    "减仓资金按未到账处理，未计入本批可用现金。",
    label="组合操作建议",
    tone="caution" if result["failed"] else "neutral",
)
fact_cards(
    [
        ("输入总资产", f"¥{result['total']:,.2f}", "包含未能取数的已填持仓"),
        ("本批拟加仓", f"¥{result['buy']:,.2f}", f"另预留申购费用 ¥{result['fee_budget']:,.2f}"),
        ("本批拟减仓", f"¥{result['sell']:,.2f}", "待到账金额，不用于本批买入"),
        (
            "剩余可用现金",
            f"¥{result['cash_after']:,.2f}",
            f"自设现金底线 ¥{result['reserve']:,.2f}",
        ),
    ]
)
st.caption(
    f"方案生成：{result['captured']}｜研究期限：{result['horizon']}交易日｜"
    "各只基金的数据日期和研究取数时间见下方。复用公开研究时，取数时间可能早于本次生成时间。"
)
if result["reserve_gap"] > 0:
    st.warning(
        f"当前现金比自设底线少{result['reserve_gap']:,.2f}元，已暂停新增申购。"
        "本版不为补足现金底线而自动卖出缺少证据的基金；请结合用款时间安排。"
    )
if result["failed"]:
    st.warning("部分基金未完成研究，已保留其原市值、暂停交易建议。请展开对应基金查看原因。")
for warning in result["warnings"]:
    st.warning(warning)

overview, actions, live_tab, evidence, sources = st.tabs(
    ["组合与分配", "逐只操作与原因", "实时板块与事件", "历史依据与关联", "数据范围与缺口"]
)
with live_tab:
    render_live(result.get("live_contexts", {}))
with overview:
    section_label("03", "组合清单", "待回款单独保留；计划金额不代表已经成交。")
    if not result["rows"]:
        st.info("本次没有待研究基金。如需选基，请填写观察名单，或勾选自动加入宽基候选后重新分析。")
    table = pd.DataFrame(
        [
            {
                "基金代码": row["code"],
                "基金名称": row["name"],
                "来源": row["source"],
                "当前市值（元）": row["current"],
                "当前占比": row["weight"],
                "本批动作": row["action"],
                "本批金额（元）": row["amount"],
                "净值截至": row["nav_date"] or "未取得",
            }
            for row in result["rows"]
        ]
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={"当前占比": st.column_config.NumberColumn(format="percent")},
    )
    st.write(
        f"单只基金上限 {result['limit']:.0%}；每只本批最多调整总资产的{result['step']:.0%}；"
        f"申购费用预算 {result['fee_rate']:.1%}。"
    )
    st.caption("总资产和占比依赖你填写的市值；本页不会用净值自动更改你的份额或实际持仓。")
    st.subheader("多只基金是否集中在同一个行业")
    exposure = result.get("sector_exposure")
    if exposure:
        st.caption(exposure["note"])
        if exposure["rows"]:
            st.dataframe(
                pd.DataFrame(exposure["rows"]),
                hide_index=True,
                width="stretch",
                column_config={
                    "占输入总资产": st.column_config.NumberColumn(format="percent"),
                    "按披露折算金额（元）": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            top = exposure["rows"][0]
            st.info(
                f"已匹配部分中，{top['行业']}的折算占比最高：占输入总资产"
                f"{top['占输入总资产']:.1%}，涉及{top['涉及基金数']}只基金。"
                "买了多只基金，也可能集中在同一行业；请结合未匹配部分一起核对。"
            )
        else:
            st.info("尚无可用于组合汇总的近期披露行业权重；不会把缺失数据显示为零风险。")
        st.write(
            f"已匹配行业折算金额 {exposure['matched']:,.2f} 元；"
            f"持仓未匹配部分 {exposure['unmapped']:,.2f} 元（不含已填现金）。"
        )
        if exposure["excluded"]:
            st.caption(
                "披露过期、缺失或行业未匹配，未纳入行业汇总：" + "、".join(exposure["excluded"])
            )
    section_label("04", "接下来怎么做", "今天、下一次净值更新、赎回到账、期限结束分开安排。")
    for index, text in enumerate(result["next_steps"], 1):
        st.write(f"**{index:02d}**　{text}")
with actions:
    st.write("每只基金都列出实际通过与未通过的条件；不把上涨概率直接当作买卖指令。")
    for row in result["rows"]:
        with st.expander(
            f"{row['action']} · {row['code']} {row['name']} · {row['amount']:+,.2f}元",
            expanded=len(result["rows"]) <= 3,
        ):
            st.write(
                f"当前市值 **{row['current']:,.2f}元**，占总资产 **{row['weight']:.1%}**。"
                f"本批计划后该基金市值约 **{row['after']:,.2f}元**（暂不计价格变动及交易费用）。"
            )
            st.caption(
                f"净值截至 {row['nav_date'] or '未取得'}｜研究取数 {row['captured'] or '未取得'}"
            )
            for reason in row["reasons"]:
                st.write(f"• {reason}")
with evidence:
    st.write("历史数据用于检查研究是否有依据，不是承诺未来收益。选基范围也不等于全市场。")
    evidence_table = pd.DataFrame(
        [
            {
                "基金代码": row["code"],
                "历史方向命中": row["accuracy"],
                "简单基线命中": row["baseline"],
                "历史扣费策略收益": row["strategy_return"],
                "策略最大回撤": row["max_drawdown"],
                "历史成交次数": row["trades"],
                "策略评价起点": row["evaluation_start"],
                "策略评价终点": row["evaluation_end"],
            }
            for row in result["rows"]
        ]
    )
    st.dataframe(evidence_table, hide_index=True, width="stretch")
    st.caption(
        "同一自动研究流程按开发段选模型，再评价留出历史；"
        "不同基金的评价区间可能不同；跨基金未作独立前瞻验证，不按这里的最高分强行挑赢家。"
    )
    st.subheader("持有基金是否容易同涨同跌")
    if result["correlations"].empty:
        st.info("至少需要两只持有基金的复权数据和60个共同收益样本，才能计算相关性。")
    else:
        st.dataframe(result["correlations"], hide_index=True, width="stretch")
        st.caption(
            "最近最多120个共同净值区间收益的相关性；越接近1，同向变化越明显。"
            "缺失日期不填零；不足60个样本或收益恒定显示为空。相关性会改变，不等于持仓重合率。"
        )
with sources:
    st.write("净值与基金目录：东方财富；A股环境：沪深300、中证500、创业板历史指数。")
    if result["catalogue"]:
        st.write("本次目录自动匹配的候选（已在持仓或观察名单中的代码会合并）：")
        st.dataframe(pd.DataFrame(result["catalogue"]), hide_index=True, width="stretch")
    for gap in result["gaps"]:
        st.write(f"• {gap}")
    for code, report in result["reports"].items():
        with st.expander(f"{code} 数据核验记录"):
            for note in report["prepared"].notes + report["warnings"]:
                st.write(f"• {note}")
st.download_button(
    "下载本批方案与全部理由",
    portfolio_markdown(result).encode("utf-8-sig"),
    "portfolio-plan.md",
    mime="text/markdown",
    key="pf_download",
)
st.caption("持仓与资金保留在当前页面会话，不写入公共研究缓存。离开页面再回来可以继续查看本次结果。")
