# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""简易分析与操作页共用结果展示。"""

import streamlit as st

from ui_kit import fact_cards, section_label, status_card

from .action_summary import action_reasons, summarize_action
from .decision import build_plan, plan_markdown


def render_plan(report, *, allow_positions):
    r, ledger = report["research"], report["ledger"]
    sm, bm = ledger.strategy_metrics, ledger.benchmark_metrics
    enabled, capital, current, limit, step = False, 10000.0, 0.0, 0.3, 0.05
    if allow_positions:
        with st.expander("可选：填写已有持仓，计算分批金额", expanded=False):
            enabled = st.checkbox("按我填写的持仓生成金额", key="easy_positions")
            capital = st.number_input("组合总资产（元）", 1.0, 1e10, 10000.0, key="easy_capital")
            current = st.slider("该基金当前仓位（%）", 0, 100, 0, key="easy_current") / 100
            limit = st.slider("我设定的该基金仓位上限（%）", 0, 100, 30, key="easy_limit") / 100
            step = st.slider("单次最多调整（百分点）", 1, 30, 5, key="easy_step") / 100
            st.caption("这里只是你的资金约束，不需要调模型；金额为费用前估算。")
    if not enabled:
        current = 0.0
    net_edge = (
        sm["total_return"] > bm["total_return"]
        and sm["n_trades"] >= 10
        and sm["max_drawdown"] >= bm["max_drawdown"]
    )
    plan = build_plan(
        nav=report["prepared"].nav,
        prob=r.latest_prob,
        horizon=r.horizon,
        current_weight=current,
        capital=capital,
        limit=limit,
        max_step=step,
        adjusted=report["prepared"].adjusted,
        evidence=r.evidence and report["profile"]["equity"],
        net_edge=net_edge,
        latest_date=r.latest_date,
        market=report["context"],
        equity_fund=report["profile"]["equity"],
    )
    if not report["profile"]["equity"]:
        plan["why"].append("尚未确认属于A股股票/偏股基金，当前流程不形成该品种的主动加仓建议。")
    # 未确认的品种不提供主动加仓金额；超出用户自设上限的风险管理仍独立显示。
    if not report["profile"]["equity"] and (
        plan["position"]["amount"] is not None and plan["position"]["amount"] > 0
    ):
        plan["headline"] = "先核对基金类型，暂不主动加仓"
        plan["today"] = "净值研究尚不能替代该类基金的专门策略，请先核对投资范围。"
        plan["position"].update(target=None, next_weight=None, amount=None)
    summary = summarize_action(plan, positions_known=enabled)
    if not enabled:
        plan["position"].update(target=None, next_weight=None, amount=None)
        plan["headline"] = f"{summary['action']}：{summary['reason']}"
        plan["today"] = summary["instruction"]
        plan["risk_excess_amount"] = 0
    else:
        plan["headline"] = f"{summary['action']}：{summary['reason']}"
    section_label(
        "02", "本次操作建议", "先看加仓、减仓还是不动；持仓与历史依据不足时，不强行交易。"
    )
    tone = (
        "caution"
        if any(word in plan["headline"] for word in ("核对", "更新", "超仓"))
        else "neutral"
    )
    status_card(summary["action"], summary["instruction"], tone=tone, label="当前操作建议")
    with st.container(border=True):
        if not enabled:
            st.caption("尚未填写真实持仓，不把空仓情景当成你的实际仓位。")
        st.write(f"**判断原因：** {summary['reason']}")
        st.write(f"**现在怎么做：** {plan['today']}")
        st.write("**为什么给出这个建议：**")
        reasons = action_reasons(
            plan,
            adjusted=report["prepared"].adjusted,
            evidence=r.evidence,
            net_edge=net_edge,
            equity_fund=report["profile"]["equity"],
            positions_known=enabled,
            current=current,
            limit=limit,
            strategy_return=sm["total_return"],
            holding_return=bm["total_return"],
            trades=sm["n_trades"],
        )
        for reason in reasons:
            st.write(f"• {reason}")
        st.write("**本次规则判断与拦截原因：**")
        for reason in plan["why"]:
            st.write(f"• {reason}")
        pos = plan["position"]
        if pos["target"] is not None:
            st.write(
                f"**仓位安排：**目标{pos['target']:.1%}，首笔后{pos['next_weight']:.1%}；"
                f"首笔金额{pos['amount']:+,.0f}元。依据：{pos['basis']}。"
            )
    a, b = st.columns(2)
    with a, st.container(border=True):
        section_label("＋", "何时加仓", "先满足条件，再考虑增加敞口")
        st.write("数据有效、历史验证有依据、走势满足规则，且加仓后不超过你设定的仓位上限。")
    with b, st.container(border=True):
        section_label("−", "何时减仓", "研究规则与个人仓位约束分开判断")
        st.write("已验证方案触发退出条件时分批减仓；超出你自设的仓位上限时，独立按上限管理。")
    with st.expander("查看预测概率与详细触发规则", expanded=False):
        st.write(f"方向判断：{plan['direction']}；上涨概率{r.latest_prob:.1%}，不是历史准确率。")
        st.write(f"加仓规则：{plan['entry_condition']}")
        st.write(f"减仓规则：{plan['exit_condition']}")
        st.caption("动作沿用原有验证、趋势、数据时效和仓位规则，不是概率过半就买。")
    with st.expander("何时失效 · 下次什么时候复查", expanded=True):
        st.write(f"**何时失效：** {plan['invalidates']}")
        st.caption(plan["review"])
    st.download_button(
        "下载这份操作策略",
        (
            plan_markdown(f"{report['code']} {r.horizon}日", plan)
            + "\n\n判断依据：\n"
            + "\n".join(f"- {reason}" for reason in reasons)
        ).encode("utf-8-sig"),
        f"{report['code']}_{r.horizon}d_plan.md",
        key="easy_download",
    )


def render_evidence(report):
    r = report["research"]
    st.write(f"自动选中：{r.selected.name}。仅按开发段命中率优先，同分比较概率误差。")
    st.write("以下为未参与本次选型的末段历史表现，不能用它反选最高分方案。")
    fact_cards(
        [
            ("模型命中率", f"{r.scores.loc['selected', 'accuracy']:.1%}", "同一留出区间，全量计分"),
            ("简单基线", f"{r.scores.loc['baseline', 'accuracy']:.1%}", "判断模型是否带来增量"),
            (
                "扣费策略收益",
                f"{report['ledger'].strategy_metrics['total_return']:.1%}",
                "历史收益，不是未来预期",
            ),
            (
                "策略最大回撤",
                f"{report['ledger'].strategy_metrics['max_drawdown']:.1%}",
                "历史最大跌幅，不是损失上限",
            ),
        ]
    )
    st.dataframe(r.scores, width="stretch")
    st.dataframe(r.selection, width="stretch")
    st.caption(
        f"非重叠样本{r.nonoverlap['n']}个；相对基线命中率差区间"
        f"[{r.edge_interval[0]:+.1%}, {r.edge_interval[1]:+.1%}]。"
        "这些历史已经研究过，不等于新的前瞻验证。"
    )
    daily = report["ledger"].daily
    st.line_chart(
        daily[["equity", "benchmark_equity"]].rename(
            columns={"equity": "扣费模型策略", "benchmark_equity": "扣费买入持有"}
        )
    )
