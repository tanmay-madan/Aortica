"""Reusable HTML building blocks for the Aortica dashboard."""

import re
from typing import Dict, List, Optional

import streamlit as st

from .theme import BORDER, MUTED, PRIMARY, PRODUCT_NAME, PRODUCT_TAGLINE, hex_to_rgba

LOGO_SVG = (
    '<svg viewBox="0 0 64 64" width="42" height="42" xmlns="http://www.w3.org/2000/svg"><defs>'
    '<linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#93303F"/>'
    '<stop offset="1" stop-color="#5A1824"/></linearGradient></defs>'
    '<rect x="2" y="2" width="60" height="60" rx="16" fill="url(#lg)"/>'
    '<path d="M18 49 V31 C18 20 25 14 32 14 C39 14 46 20 46 31 V49" fill="none" stroke="#FFF" stroke-width="4.2" stroke-linecap="round"/>'
    '<path d="M18 35 H24.5 L28 28.5 L32 41 L35.5 33 H46" fill="none" stroke="#E9C98F" stroke-width="3.4" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


def _flatten(markup: str) -> str:
    # Markdown treats indented lines as code blocks, so collapse all line breaks + indentation.
    return re.sub(r"\n\s*", " ", markup).strip()


def html(markup: str) -> None:
    st.markdown(_flatten(markup), unsafe_allow_html=True)


def header(kicker: str, title: str, subtitle: str, patient_label: str, patient_meta: str) -> None:
    html(f"""<div class="mh-header"><div><div class="mh-kicker">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>
        <div class="mh-patient"><div class="lbl">Active patient</div><div class="val">{patient_label}</div>
        <div class="meta">{patient_meta}</div></div></div>
        <svg class="mh-ecg" viewBox="0 0 1200 34" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M0 22 H520 L532 22 L540 14 L548 22 L566 22 L574 27 L584 3 L596 33 L604 22 L626 22 L640 15 L656 22 H1200"
        fill="none" stroke="#7A2333" stroke-opacity=".55" stroke-width="1.6" stroke-linejoin="round"/></svg>""")


def section(title: str, subtitle: str = "", number: Optional[str] = None) -> None:
    n = f'<div class="n">{number}</div>' if number else ""
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    html(f'<div class="mh-section">{n}<h3>{title}</h3>{sub}</div>')


def stat_card(eyebrow: str, value: str, sub: str, color: str, fill_pct: Optional[float] = None, tag: str = "") -> str:
    bar = ""
    if fill_pct is not None:
        pct = max(0.0, min(100.0, fill_pct))
        bar = f'<div class="mh-bar"><div style="width:{pct:.1f}%;background:{color}"></div></div>'
    tag_html = (f'<span class="mh-pill" style="color:{color};background:{hex_to_rgba(color,.08)};'
                f'border:1px solid {hex_to_rgba(color,.25)}">{tag}</span>') if tag else ""
    return (f'<div class="mh-card"><div class="mh-eyebrow">{eyebrow}{tag_html}</div>'
            f'<div class="mh-big" style="color:{color}">{value}</div><div class="mh-sub">{sub}</div>{bar}</div>')


def tier_banner(tier_num: int, title: str, body: str, color: str) -> None:
    html(f"""<div class="mh-tier" style="border-left:4px solid {color}">
        <div class="badge" style="background:{color}">Tier {tier_num}</div>
        <div><h4>{title}</h4><p>{body}</p></div></div>""")


def bullet_list(items: List[str], numbered: bool = True) -> str:
    cls = "mh-list" if numbered else "mh-list plain"
    return f'<ul class="{cls}">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def card(inner: str, padding: str = "20px 22px") -> str:
    return f'<div class="mh-card" style="padding:{padding}">{inner}</div>'


def pathway(steps: List[Dict]) -> None:
    if not steps:
        html(card(f'<span style="color:{MUTED}">Current certainty already meets the target. No further testing is needed.</span>'))
        return
    parts = []
    for i, s in enumerate(steps):
        if i:
            parts.append('<div class="mh-arrow">›</div>')
        parts.append(
            f'<div class="mh-step"><div class="k">STEP {i + 1}</div><div class="t">{s["name"]}</div>'
            f'<div class="m">${s["cost"]:,.0f} &nbsp;·&nbsp; discomfort {s["discomfort"]:.1f}</div>'
            f'<div class="m">Uncertainty after: {s["entropy"]:.3f} bits</div></div>'
        )
    html('<div class="mh-path">' + "".join(parts) + "</div>")


def vital_rows(rows: List[tuple]) -> str:
    out = []
    for label, value, status, color in rows:
        pill = (f'<span class="mh-pill" style="margin-left:10px;color:{color};background:{hex_to_rgba(color,.08)};'
                f'border:1px solid {hex_to_rgba(color,.28)}">{status}</span>')
        out.append(f'<div class="mh-row"><span class="l">{label}</span><span class="v">{value}{pill}</span></div>')
    return "".join(out)


def brand() -> None:
    html(f'<div class="mh-brand">{LOGO_SVG}<div><b>{PRODUCT_NAME}</b><small>{PRODUCT_TAGLINE}</small></div></div>')


def side_stats(items: List[tuple]) -> None:
    html('<div class="mh-sidestats">' + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in items) + "</div>")


def disclaimer() -> None:
    html('<div class="mh-note"><b>Research prototype.</b> Not a validated medical device. Risk tiers, test costs '
         'and recommendations are simulated and are not clinical advice.</div>')


def kv_table(rows: Dict[str, str]) -> str:
    return "".join(f'<div class="mh-row"><span class="l">{k}</span><span class="v">{v}</span></div>' for k, v in rows.items())


def empty_state(text: str) -> None:
    html(card(f'<div class="mh-empty">{text}</div>'))


def brief(headline: str, chips: List[tuple], score: float, extra: str = "") -> None:
    chip_html = "".join(f'<span class="mh-chip"><i style="background:{c}"></i>{t}</span>' for t, c in chips)
    pos = max(1.0, min(99.0, score))
    html(f"""<div class="mh-brief"><div class="top"><span class="live"><i></i>Clinical brief · updated live</span>{extra}</div>
        <p class="lead">{headline}</p>
        <div class="mh-spectrum"><div class="track"><div class="pin" style="left:{pos:.1f}%"></div></div>
        <div class="ticks"><span style="width:25%"><b>Low</b> 0–25</span><span style="width:30%"><b>Moderate</b> 25–55</span><span style="width:25%"><b>High</b> 55–80</span><span style="width:20%"><b>Critical</b> 80–100</span></div></div>
        <div class="mh-chips">{chip_html}</div></div>""")


def live_risk(score: float, label: str, color: str) -> None:
    html(f"""<div class="mh-live"><div class="row"><span>Composite risk</span>
        <span class="t" style="background:{color}">{label}</span></div><b>{score:.1f}%</b>
        <div class="bar"><div style="width:{score:.1f}%;background:{color}"></div></div></div>""")


def kpis(items: List[tuple]) -> str:
    return '<div class="mh-kpi">' + "".join(f'<div><span>{k}</span><b style="color:{c}">{v}</b></div>' for k, v, c in items) + "</div>"
