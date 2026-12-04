# free signals: https://194-242-56-10.sslip.io/m/gh
"""附加页面的轻量视觉组件，不改变分析或原工作台主题。"""

from html import escape
from pathlib import Path

import streamlit as st

from advanced_app import DARK, LIGHT, inject_css, render_theme_sidebar, sync_theme, theme

CSS = Path(__file__).resolve().parent / "ui_style.css"


def shell(section, index):
    sync_theme()
    inject_css()
    render_theme_sidebar(st.sidebar)
    st.html(f"<style>{CSS.read_text(encoding='utf-8')}</style>")
    st.markdown(
        '<div class="fs-ui-marker"></div>'
        '<div class="fs-masthead">'
        '<div class="fs-brand"><span class="fs-logo" aria-hidden="true">F<span>↗</span></span>'
        "<div>FUND SIGNAL<small>研究有依据 · 决策有边界</small></div></div>"
        f'<div class="fs-section-tag">{escape(index)} / {escape(section)}</div></div>',
        unsafe_allow_html=True,
    )


def build_nav_figure(nav, *, dark=False):
    """只画已发生的净值；均线先在完整历史上计算，再截取展示窗口。"""
    import plotly.graph_objects as go

    palette = DARK if dark else LIGHT
    history = nav.loc[:, ["date", "nav"]].sort_values("date").copy()
    history["ma60"] = history.nav.rolling(60).mean()
    history = history.tail(260)
    fig = go.Figure()
    for column, name, color in [
        ("nav", "历史净值", palette["info"]),
        ("ma60", "60日均线", palette["accent"]),
    ]:
        fig.add_trace(
            go.Scatter(
                x=history.date,
                y=history[column],
                name=name,
                mode="lines",
                line=dict(color=color, width=2 if column == "nav" else 1.5),
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.4f}<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=palette["text"]),
        legend=dict(orientation="h", y=1.18, x=0),
        hovermode="x unified",
        xaxis=dict(showgrid=False, title=None),
        yaxis=dict(gridcolor=palette["grid"], title="净值", fixedrange=True),
    )
    return fig


def nav_chart(nav):
    section_label("03", "净值走势与趋势参照", "仅展示已发生的历史，不是未来净值预测线。")
    st.plotly_chart(
        build_nav_figure(nav, dark=theme()["base"] == "dark"),
        width="stretch",
        config={"displayModeBar": False, "scrollZoom": False},
    )
    st.caption("最近260个净值交易日；60日均线使用更早历史计算。口径与本次分析数据一致。")


def intro_steps():
    st.markdown(
        '<div class="fs-steps">'
        "<div><span>01</span><strong>选一只基金</strong><small>输入6位代码，选择预测天数</small></div>"
        "<div><span>02</span><strong>自动核验与比较</strong><small>净值、分红、模型和历史依据</small></div>"
        "<div><span>03</span><strong>看懂操作策略</strong><small>现在怎么做，何时改变判断</small></div>"
        "</div>",
        unsafe_allow_html=True,
    )


def section_label(number, title, description=""):
    st.markdown(
        f'<div class="fs-section-label"><span>{escape(number)}</span>'
        f"<div><strong>{escape(title)}</strong>"
        f"<small>{escape(description)}</small></div></div>",
        unsafe_allow_html=True,
    )


def status_card(title, text, *, tone="neutral", label="分析结论"):
    tone = tone if tone in {"neutral", "caution", "positive"} else "neutral"
    st.markdown(
        f'<div class="fs-decision fs-decision-{tone}">'
        f'<div class="fs-card-label"><span class="fs-dot" aria-hidden="true"></span>'
        f"{escape(label)}</div><h3>{escape(title)}</h3><p>{escape(text)}</p></div>",
        unsafe_allow_html=True,
    )


def fact_cards(items):
    cards = "".join(
        f'<div class="fs-fact"><span>{escape(str(title))}</span>'
        f"<strong>{escape(str(value))}</strong><small>{escape(str(note))}</small></div>"
        for title, value, note in items
    )
    st.markdown(f'<div class="fs-facts">{cards}</div>', unsafe_allow_html=True)


def empty_state(title, text):
    st.markdown(
        '<div class="fs-empty"><div class="fs-empty-symbol" aria-hidden="true">↗</div>'
        f"<div><strong>{escape(title)}</strong><p>{escape(text)}</p></div></div>",
        unsafe_allow_html=True,
    )
