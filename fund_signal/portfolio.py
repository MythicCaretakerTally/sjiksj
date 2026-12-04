"""组合资金约束：研究信号不直接等于可支付的交易指令。"""

import math
import re

import pandas as pd

from .action_summary import action_reasons
from .decision import build_plan
from .exposure import sector_exposure

MAX_FUNDS = 8
INDEX_GROUPS = ("沪深300", "中证500", "创业板")
GAPS = [
    "基金净值是已公布日净值，尚未接入盘中估值或板块实时行情。",
    "全球重大事件、贸易量、行业供需和板块成交量尚未接入，本次未使用这些因素。",
    "未取得穿透持仓，不把基金收益相关性当作持仓重合率。",
    "未核验每只基金的申赎开放、限购、最低申购额、持有天数和实际费率，执行前须核对。",
    "候选仅覆盖本次列出的基金；没有证明全市场最优，也不能保证盈利。",
]


def parse_positions(text):
    positions = {}
    for number, line in enumerate(text.strip().splitlines(), 1):
        if not line.strip():
            continue
        cells = re.split(r"[,，\s]+", line.strip())
        if len(cells) != 2 or not re.fullmatch(r"[0-9]{6}", cells[0]):
            raise ValueError(f"第{number}行请填写：6位基金代码 当前市值，例如000001 5000。")
        try:
            amount = float(cells[1])
        except ValueError as err:
            raise ValueError(f"第{number}行市值不是有效金额。") from err
        if not math.isfinite(amount) or amount < 0:
            raise ValueError(f"第{number}行市值必须是有限的非负金额。")
        positions[cells[0]] = positions.get(cells[0], 0) + amount
    if len(positions) > MAX_FUNDS or not math.isfinite(sum(positions.values())):
        raise ValueError(f"本批最多分析{MAX_FUNDS}只不同基金，金额总和须有效。")
    return positions


def parse_watchlist(text):
    codes = list(dict.fromkeys(re.split(r"[,，\s]+", text.strip()))) if text.strip() else []
    if any(not re.fullmatch(r"[0-9]{6}", code) for code in codes) or len(codes) > MAX_FUNDS:
        raise ValueError(f"观察名单须为6位基金代码，最多{MAX_FUNDS}只。")
    return codes


def index_group(name):
    return next((group for group in INDEX_GROUPS if group in name), None)


def build_portfolio(
    positions,
    cash,
    reports,
    *,
    errors=None,
    limit=0.3,
    reserve=0.2,
    step=0.05,
    fee_rate=0.015,
    near_term=False,
    now=None,
    live_contexts=None,
):
    """统一约束金额，不用同批赎回款支付新增申购；未知持仓始终保留。"""
    errors = errors or {}
    codes = set(positions) | set(reports) | set(errors)
    numbers = [cash, limit, reserve, step, fee_rate, *positions.values()]
    if (
        not all(math.isfinite(x) for x in numbers)
        or cash < 0
        or any(x < 0 for x in positions.values())
        or not 0 < limit <= 1
        or not 0 <= reserve <= 1
        or not 0 < step <= 1
        or not 0 <= fee_rate <= 0.1
        or any(not re.fullmatch(r"[0-9]{6}", c) for c in codes)
        or len(codes) > MAX_FUNDS
    ):
        raise ValueError("金额、基金代码或资金约束无效。")
    total = math.fsum([cash, *positions.values()])
    if not math.isfinite(total) or total <= 0:
        raise ValueError("请填写大于零的持仓市值或可用现金。")
    today = pd.Timestamp.now().normalize() if now is None else pd.Timestamp(now).normalize()
    rows = []
    for code in sorted(codes):
        current = positions.get(code, 0.0)
        row = dict(
            code=code,
            name=code,
            current=current,
            weight=current / total,
            amount=0.0,
            desired=0.0,
            action="不动",
            reasons=[],
            nav_date=None,
            accuracy=None,
            baseline=None,
            strategy_return=None,
            captured=None,
            group=None,
            source="持仓" if current > 0 else "候选",
            evaluation_start=None,
            evaluation_end=None,
            max_drawdown=None,
            trades=None,
        )
        r = reports.get(code)
        if r is None:
            row["reasons"] = [
                f"分析未完成：{errors.get(code, '没有可用研究结果')}。",
                "仍按你填写的市值计入总资产；先核对数据，不自动卖出或补仓。",
            ]
            rows.append(row)
            continue
        research, prepared = r["research"], r["prepared"]
        sm, bm = r["ledger"].strategy_metrics, r["ledger"].benchmark_metrics
        edge = (
            sm["total_return"] > bm["total_return"]
            and sm["n_trades"] >= 10
            and sm["max_drawdown"] >= bm["max_drawdown"]
        )
        plan = build_plan(
            nav=prepared.nav,
            prob=research.latest_prob,
            horizon=research.horizon,
            current_weight=current / total,
            capital=total,
            limit=limit,
            max_step=step,
            adjusted=prepared.adjusted,
            evidence=research.evidence and r["profile"]["equity"],
            net_edge=edge,
            latest_date=research.latest_date,
            market=r["context"],
            equity_fund=r["profile"]["equity"],
            now=today,
        )
        row.update(
            name=r["profile"]["name"],
            nav_date=str(pd.Timestamp(research.latest_date).date()),
            captured=r["captured"],
            group=index_group(r["profile"]["name"]),
            accuracy=float(research.scores.loc["selected", "accuracy"]),
            baseline=float(research.scores.loc["baseline", "accuracy"]),
            strategy_return=float(sm["total_return"]),
            max_drawdown=float(sm["max_drawdown"]),
            trades=int(sm["n_trades"]),
        )
        daily = getattr(r["ledger"], "daily", None)
        if daily is not None and len(daily):
            row.update(
                evaluation_start=str(pd.Timestamp(daily.index.min()).date()),
                evaluation_end=str(pd.Timestamp(daily.index.max()).date()),
            )
        row["reasons"] = (
            action_reasons(
                plan,
                adjusted=prepared.adjusted,
                evidence=research.evidence,
                net_edge=edge,
                equity_fund=r["profile"]["equity"],
                positions_known=True,
                current=current / total,
                limit=limit,
                strategy_return=sm["total_return"],
                holding_return=bm["total_return"],
                trades=sm["n_trades"],
                live_connected=code in (live_contexts or {}),
            )
            + list(plan["why"])
            + list(r["warnings"])
        )
        proposed = plan["position"]["amount"]
        age = (today - pd.Timestamp(research.latest_date).normalize()).days
        if proposed is not None and math.isfinite(proposed) and 0 <= age <= 7:
            row["desired"] = max(-min(current, step * total), proposed)
            if row["desired"] > 0:
                row["desired"] = min(row["desired"], step * total, max(0, limit * total - current))
                if not (
                    prepared.adjusted and research.evidence and edge and r["profile"]["equity"]
                ):
                    row["desired"] = 0
        if near_term and row["desired"] > 0:
            row["desired"] = 0
            row["reasons"].append("资金近期需要使用，本次暂停主动加仓，先保留现金。")
        live = (live_contexts or {}).get(code)
        if live_contexts is not None and not live and row["desired"] > 0:
            row["desired"] = 0
            row["reasons"].append(
                "本次缺少该基金的实时背景核验结果，本批暂停新增申购；请刷新后复查。"
            )
        if live:
            row["reasons"].extend(live["reasons"])
            if (live["pause_buy"] or not live.get("buy_check_available", True)) and row[
                "desired"
            ] > 0:
                row["desired"] = 0
                row["reasons"].append("模型原拟加仓未通过当期行情与时效检查，本批金额改为0元。")
        rows.append(row)
    # 同指数不同时新增；先尊重已有持仓，再按代码排序，不用留出分数挑赢家。
    occupied = {r["group"] for r in rows if r["current"] > 0 and r["group"]}
    for row in sorted(rows, key=lambda r: (-r["current"], r["code"])):
        if row["desired"] <= 0 or not row["group"]:
            continue
        if row["current"] == 0 and row["group"] in occupied:
            row["desired"] = 0
            row["reasons"].append("组合已持有或已安排相同指数的基金，避免本批重复新增。")
        else:
            occupied.add(row["group"])
    budget = max(0.0, cash - reserve * total)
    requested = math.fsum(max(0, r["desired"]) for r in rows)
    factor = min(1.0, budget / (requested * (1 + fee_rate))) if requested else 0.0
    for row in rows:
        desired = row["desired"]
        row["amount"] = (
            math.floor(desired * factor * 100) / 100
            if desired > 0
            else -math.floor(abs(desired) * 100) / 100
        )
        amount = row["amount"]
        row["action"] = "加仓" if amount > 0 else ("减仓" if amount < 0 else "不动")
        row["after"] = row["current"] + amount
        if desired > 0 and factor < 1:
            row["reasons"].append("已按组合现金底线和费用预算同比缩减申购，赎回款未计入可用资金。")
        if amount > 0:
            row["reasons"].append(
                f"本批先考虑{amount:,.2f}元；下次净值更新后重新检查，不连续追买。"
            )
        elif amount < 0:
            row["reasons"].append(f"本批分步减少{abs(amount):,.2f}元；先核对持有天数和赎回费。")
        else:
            row["reasons"].append("本批不安排交易；等待新的净值和证据，现金不必全部用完。")
    buy = math.fsum(max(0, r["amount"]) for r in rows)
    sell = -math.fsum(min(0, r["amount"]) for r in rows)
    fee_budget = buy * fee_rate
    return dict(
        total=total,
        cash=cash,
        buy=buy,
        sell=sell,
        fee_budget=fee_budget,
        cash_after=cash - buy - fee_budget,
        reserve=reserve * total,
        rows=rows,
        failed=list(errors),
        gaps=(
            GAPS
            if live_contexts is None
            else list(
                dict.fromkeys(
                    GAPS[3:]
                    + [gap for live in live_contexts.values() for gap in live["gaps"]]
                    + [
                        f"{code}：本次未取得实时背景核验结果。"
                        for code in reports
                        if not live_contexts.get(code)
                    ]
                )
            )
        ),
        live_contexts=live_contexts or {},
        limit=limit,
        step=step,
        fee_rate=fee_rate,
        sector_exposure=sector_exposure(positions, total, live_contexts or {}, now=now),
        captured=str(pd.Timestamp.now()),
        near_term=near_term,
        reserve_gap=max(0, reserve * total - cash),
        next_steps=[
            "今天：先核对基金开放状态、最低申购金额、持有天数和实际费用，再决定是否采用本批金额。",
            "下一次已公布净值更新后：刷新分析，重新检查验证、走势和现金，决定下一笔；不重复执行旧报告。",
            "赎回实际到账后：重新填写可用现金，再安排申购；到账前不使用待回款。",
            "所选研究期限结束时：记录实际收益、费用与同期持有表现，检查方案是否仍有优势。",
        ],
    )


def correlation_table(positions, reports):
    """仅比较已复权、同期日收益；不足60个共同样本不输出数字。"""
    series = {}
    for code, value in positions.items():
        r = reports.get(code)
        if value <= 0 or r is None or not r["prepared"].adjusted:
            continue
        frame = r["prepared"].nav
        values = frame.set_index("date").nav.sort_index()
        values = values.loc[values.index <= pd.Timestamp.now().normalize()]
        # 不填补缺失日期；使用共同净值区间两端计算相同周期收益。
        series[code] = values
    rows = []
    codes = sorted(series)
    for i, code in enumerate(codes):
        for other in codes[i + 1 :]:
            common = pd.concat([series[code], series[other]], axis=1, join="inner").tail(121)
            returns = common.pct_change(fill_method=None).dropna()
            corr = returns.iloc[:, 0].corr(returns.iloc[:, 1]) if len(returns) >= 60 else None
            rows.append(
                {
                    "基金一": code,
                    "基金二": other,
                    "共同收益样本": len(returns),
                    "收益相关性": corr if corr is not None and math.isfinite(corr) else None,
                }
            )
    return pd.DataFrame(rows)


def portfolio_markdown(result):
    lines = [
        "# 持仓诊断与选基",
        f"生成时间：{result['captured']}",
        f"输入总资产：{result['total']:,.2f}元；可用现金：{result['cash']:,.2f}元。",
        f"本批申购：{result['buy']:,.2f}元；赎回：{result['sell']:,.2f}元（未到账）。",
        f"申购费用预留：{result['fee_budget']:,.2f}元；剩余可用现金：{result['cash_after']:,.2f}元。",
        "金额仅为本批计划，执行前须核验费率和申赎限制；不保证盈利。",
    ]
    for row in result["rows"]:
        lines.extend(
            [
                f"\n## {row['code']} {row['name']}：{row['action']} {row['amount']:+,.2f}元",
                f"当前市值：{row['current']:,.2f}元；净值截至：{row['nav_date'] or '未取得'}；"
                f"研究取数时间：{row['captured'] or '未取得'}。",
                f"历史策略评价区间：{row['evaluation_start'] or '未取得'}"
                f"至{row['evaluation_end'] or '未取得'}；不同基金的区间可能不同。",
                *[f"- {reason}" for reason in row["reasons"]],
            ]
        )
    lines.extend(["\n## 接下来怎么做", *result["next_steps"], "\n## 分析缺口", *result["gaps"]])
    exposure = result.get("sector_exposure")
    if exposure:
        lines.extend(
            [
                "\n## 组合行业集中度（按披露折算）",
                exposure["note"],
                f"已匹配行业：{exposure['matched']:,.2f}元；持仓未匹配部分：{exposure['unmapped']:,.2f}元。",
                *[
                    f"- {row['行业']}：{row['按披露折算金额（元）']:,.2f}元，"
                    f"占输入总资产{row['占输入总资产']:.1%}，涉及{row['涉及基金数']}只基金；"
                    f"{row['来源及披露日期']}"
                    for row in exposure["rows"]
                ],
            ]
        )
    for code, live in result.get("live_contexts", {}).items():
        lines.extend([f"\n## {code} 实时背景证据", f"抓取时间：{live.get('captured', '未知')}"])
        lines.extend(
            f"- {q['name']}：{q['pct']:+.2f}%，成交额{q['turnover']:,.0f}元；"
            f"行情时间{q['quote_time']}；{q['status']}。"
            for q in live.get("sectors", []) + live.get("indexes", [])
        )
        lines.extend(
            f"- {event['title']}｜{event['source']}｜{event['published']}｜{event['url']}\n"
            f"  影响核对：{event['implication']}"
            for event in live.get("events", [])
        )
        trade = live.get("trade")
        if trade:
            lines.append(f"- 贸易统计：{trade['period']}；{trade['scope']}；{trade['url']}")
    return "\n\n".join(lines)
