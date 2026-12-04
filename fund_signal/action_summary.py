"""把已完成风控的仓位计划转换成动作，随应用包加载，不依赖启动目录。"""

import math


def summarize_action(plan, *, positions_known):
    amount = plan["position"]["amount"]
    if not positions_known:
        return {
            "action": "不动",
            "instruction": "先不执行加减仓；如需判断已有持仓，请填写下方的持仓信息。",
            "reason": "尚未填写实际仓位，不能把空仓情景当作你的买卖建议。",
        }
    if amount is None or not math.isfinite(amount) or abs(amount) < 0.01:
        action = "不动"
    else:
        action = "加仓" if amount > 0 else "减仓"
    return {"action": action, "instruction": plan["today"], "reason": plan["headline"]}


def action_reasons(
    plan,
    *,
    adjusted,
    evidence,
    net_edge,
    equity_fund,
    positions_known,
    current,
    limit,
    strategy_return,
    holding_return,
    trades,
    live_connected=False,
):
    """逐项呈现实际检查结果，失败原因不能被较高的预测概率掩盖。"""
    return [
        (
            "数据核验：分红与拆分已核对。"
            if adjusted
            else "数据核验未完成：分红或拆分可能影响走势，暂不据此交易。"
        ),
        (
            "历史方向验证：通过相对简单基线的优势检查，但不代表未来仍然有效。"
            if evidence
            else "历史方向验证：尚未通过相对简单基线的优势检查，不凭预测数字买卖。"
        ),
        (
            f"扣费实测：策略收益{strategy_return:+.1%}，持有对照{holding_return:+.1%}，"
            f"成交{trades}次。"
            + (
                "收益、成交数及回撤检查均通过；仅说明这段历史满足研究条件。"
                if net_edge
                else "未同时满足收益优于持有、至少10次成交、回撤不劣于持有，"
                "不足以支持按模型主动调仓。"
            )
        ),
        "当前走势：" + plan["market"],
        (
            "市场环境：" + plan["market_context"] + "；市场偏弱或数据不明时只拦截新增仓位。"
            if equity_fund
            else "适用范围：尚未确认属于A股股票/偏股基金，不套用A股主动加仓建议。"
        ),
        (
            "实时背景：本次关联行情、事件和贸易数据的成功项、缺口及作用见后续理由；"
            "不把未验证的新因素写入历史准确率。"
            if live_connected
            else "分析缺口：当前尚未纳入该板块的全球重大事件、进出口贸易量、行业供需与成交量数据；"
            "本结论不是结合这些因素的完整判断。"
        ),
        (
            f"个人仓位：当前{current:.0%}，自设上限{limit:.0%}。"
            + (
                "已超限，减仓来自你的风险约束，不是预测一定会跌。"
                if current > limit
                else "未超限；仍须同时满足数据、验证与交易规则。"
            )
            if positions_known
            else "个人仓位：尚未填写，所以不把假设的空仓或模拟金额当作你的实际买卖建议。"
        ),
    ]
