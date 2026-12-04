# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import pytest

from fund_signal.action_summary import action_reasons, summarize_action


@pytest.mark.parametrize(
    ("amount", "expected"), [(500, "加仓"), (-500, "减仓"), (0, "不动"), (None, "不动")]
)
def test_action_comes_from_final_plan_not_probability(amount, expected):
    plan = {"position": {"amount": amount}, "today": "执行安排", "headline": "判断依据"}
    result = summarize_action(plan, positions_known=True)
    assert result["action"] == expected
    assert result["instruction"] == "执行安排"


@pytest.mark.parametrize("amount", [500, -500, None])
def test_unknown_holdings_never_present_empty_position_as_personal_advice(amount):
    plan = {"position": {"amount": amount}, "today": "执行安排", "headline": "判断依据"}
    result = summarize_action(plan, positions_known=False)
    assert result["action"] == "不动"
    assert "持仓" in result["instruction"]


@pytest.mark.parametrize("amount", [float("nan"), float("inf"), -0.001])
def test_invalid_or_negligible_amount_does_not_trigger_trade(amount):
    plan = {"position": {"amount": amount}, "today": "执行安排", "headline": "判断依据"}
    assert summarize_action(plan, positions_known=True)["action"] == "不动"


def test_reasons_disclose_failed_checks_and_unconnected_global_factors():
    reasons = action_reasons(
        {"market": "净值低于均线", "market_context": "数据不明"},
        adjusted=False,
        evidence=False,
        net_edge=False,
        equity_fund=True,
        positions_known=True,
        current=0.5,
        limit=0.3,
        strategy_return=-0.02,
        holding_return=0.03,
        trades=2,
    )
    text = "\n".join(reasons)
    assert "尚未通过" in text
    assert "成交2次" in text
    assert "已超限" in text
    assert "全球重大事件" in text
    assert "分析缺口" in text
