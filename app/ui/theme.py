"""
Aortica design system: colour tokens, global CSS and the Plotly chart template.
A formal, light, editorial look: ivory canvas, deep navy ink, oxblood brand accent,
serif display type and muted clinical risk colours.
"""

import plotly.graph_objects as go
import plotly.io as pio

PRODUCT_NAME = "Aortica"
PRODUCT_TAGLINE = "Cardiovascular Intelligence"

# ----------------------------------------------------------------------------------
# Colour tokens
# ----------------------------------------------------------------------------------
BG = "#F6F4EF"          # warm ivory canvas
SURFACE = "#FFFFFF"
SURFACE_2 = "#FBFAF7"
BORDER = "rgba(20,33,61,0.10)"
TEXT = "#14213D"        # deep navy ink
MUTED = "#5E6577"
FAINT = "#9AA0AD"

PRIMARY = "#7A2333"     # oxblood - brand
ACCENT = "#1F4E79"      # slate navy blue
VIOLET = "#6B5B95"      # muted plum
PINK = "#B5838D"        # dusty rose
GOLD = "#B08D57"        # brushed gold detail

RISK_LOW = "#3E7C59"    # forest
RISK_MOD = "#C1912E"    # ochre
RISK_HIGH = "#C2642F"   # terracotta
RISK_CRIT = "#9B2C2C"   # crimson

SERIES = [ACCENT, PRIMARY, GOLD, VIOLET, RISK_LOW, RISK_HIGH, PINK]
GRID = "rgba(20,33,61,0.07)"
NEUTRAL_LOW = "#EFEBE3"  # low end of sequential scales

TERM_COLORS = {"Low": RISK_LOW, "Moderate": RISK_MOD, "High": RISK_HIGH, "Critical": RISK_CRIT}

FONT_BODY = "Inter, 'Helvetica Neue', Arial, sans-serif"
FONT_DISPLAY = "'Source Serif 4', Georgia, Gelasio, 'Times New Roman', serif"
FONT_NUM = FONT_BODY  # tabular numerals via CSS, no monospace


def risk_color(score: float) -> str:
    if score < 25:
        return RISK_LOW
    if score < 55:
        return RISK_MOD
    if score < 80:
        return RISK_HIGH
    return RISK_CRIT


def risk_label(score: float) -> str:
    if score < 25:
        return "Low"
    if score < 55:
        return "Moderate"
    if score < 80:
        return "High"
    return "Critical"


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ----------------------------------------------------------------------------------
# Plotly template
# ----------------------------------------------------------------------------------
def register_plotly_template() -> None:
    axis = dict(automargin=True, gridcolor=GRID, zerolinecolor="rgba(20,33,61,0.15)", linecolor="rgba(20,33,61,0.18)",
                tickfont=dict(color=MUTED, size=11), title_font=dict(color=MUTED, size=12))
    template = go.layout.Template()
    template.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_BODY, color=TEXT, size=12.5),
        title=dict(font=dict(family=FONT_DISPLAY, size=16, color=TEXT), x=0.0, xanchor="left", y=0.97),
        colorway=SERIES,
        margin=dict(l=52, r=20, t=52, b=96),
        xaxis=axis, yaxis=axis,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=11.5), orientation="h",
                    yanchor="top", y=-0.24, xanchor="left", x=0.0),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor="rgba(20,33,61,0.2)", font=dict(color=TEXT, family=FONT_BODY)),
        polar=dict(bgcolor="rgba(0,0,0,0)",
                   radialaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=FAINT, size=9)),
                   angularaxis=dict(gridcolor=GRID, linecolor="rgba(20,33,61,0.15)", tickfont=dict(color=MUTED, size=11))),
    )
    pio.templates["aortica"] = template
    pio.templates.default = "aortica"


PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


# ----------------------------------------------------------------------------------
# Global CSS
# ----------------------------------------------------------------------------------
GLOBAL_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600;8..60,700&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {{
    font-family: {FONT_BODY};
    font-feature-settings: "tnum" 1, "cv11" 1;
}}
.stApp {{ background: {BG}; color: {TEXT}; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1380px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer, .stDeployButton, [data-testid="stToolbar"] {{ visibility: hidden; }}
h1, h2, h3, h4 {{ font-family: {FONT_DISPLAY}; color: {TEXT}; letter-spacing: -0.01em; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background: {TEXT}; border-right: none; }}
section[data-testid="stSidebar"] * {{ color: #E9EAF0; }}
section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small {{ color: #A9AEBD !important; }}
section[data-testid="stSidebar"] h4 {{ color: #FFFFFF; font-size: 1rem; margin-top: .4rem; }}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {{ background: #1C2A4A !important; border-color: rgba(255,255,255,0.18) !important; }}
section[data-testid="stSidebar"] [data-baseweb="select"] * {{ color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF; }}
section[data-testid="stSidebar"] [data-baseweb="select"] svg {{ fill: #C9CDD8 !important; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] {{ background: #1C2A4A !important; border: 1px solid rgba(255,255,255,0.18) !important; border-radius: 10px; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] input {{ color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important; background: transparent !important; font-weight: 500; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] button svg {{ color: #C9CDD8 !important; }}
section[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"], section[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] {{ color: #8C92A3 !important; }}
section[data-testid="stSidebar"] [data-testid="stThumbValue"] {{ color: #E7C9A0 !important; font-weight: 600; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.12); }}

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] {{ gap: 28px; border-bottom: 1px solid {BORDER}; background: transparent; }}
.stTabs [role="tab"] {{ height: 46px; padding: 0 2px; background: transparent; color: {MUTED}; }}
.stTabs [role="tab"] p {{ font-size: .95rem; font-weight: 550; letter-spacing: .005em; }}
.stTabs [role="tab"]:hover p {{ color: {TEXT}; }}
.stTabs [aria-selected="true"] p {{ color: {TEXT} !important; font-weight: 650; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {PRIMARY} !important; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 1.4rem; }}

/* ---------- widgets ---------- */
div[data-testid="stMetric"] {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 18px;
    box-shadow: 0 1px 2px rgba(20,33,61,0.04);
}}
div[data-testid="stMetricValue"] {{ font-weight: 600; color: {TEXT}; font-size: 1.7rem; }}
div[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-weight: 550; font-size: .8rem; }}
div[data-testid="stExpander"] details {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
.stButton > button, .stDownloadButton > button {{
    border-radius: 10px; font-weight: 600; border: 1px solid {TEXT}; background: {TEXT}; color: #FFFFFF;
    padding: .55rem 1.1rem; transition: all .15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{ background: {PRIMARY}; border-color: {PRIMARY}; color: #FFFFFF; }}
.stButton > button p, .stDownloadButton > button p {{ color: #FFFFFF; }}
div[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 12px; overflow: hidden; background: {SURFACE}; }}
div[data-testid="stPlotlyChart"] {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; padding: 10px 10px 2px 10px;
    box-shadow: 0 1px 2px rgba(20,33,61,0.04), 0 8px 24px rgba(20,33,61,0.04);
}}
.katex {{ font-size: 1.04em; color: {TEXT}; }}
hr {{ border-color: {BORDER}; }}

/* ---------- header ---------- */
.mh-header {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 24px;
    padding: 6px 0 22px; border-bottom: 1px solid {BORDER}; margin-bottom: 6px; }}
.mh-kicker {{ font-size: .72rem; font-weight: 650; letter-spacing: .18em; text-transform: uppercase; color: {PRIMARY}; }}
.mh-header h1 {{ font-family: {FONT_DISPLAY} !important; font-size: 2.3rem; font-weight: 600; margin: 6px 0 6px; line-height: 1.12; letter-spacing: -0.015em; padding: 0; }}
.mh-header p {{ color: {MUTED}; margin: 0; font-size: 1rem; max-width: 760px; line-height: 1.55; }}
.mh-patient {{ text-align: right; min-width: 340px; }}
.mh-patient .lbl {{ font-size: .7rem; letter-spacing: .14em; text-transform: uppercase; color: {FAINT}; font-weight: 600; }}
.mh-patient .val {{ font-family: {FONT_DISPLAY}; font-size: 1.2rem; color: {TEXT}; margin-top: 2px; }}
.mh-patient .meta {{ color: {MUTED}; font-size: .85rem; }}

/* ---------- cards ---------- */
.mh-card {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; padding: 20px 22px; height: 100%;
    box-shadow: 0 1px 2px rgba(20,33,61,0.04), 0 8px 24px rgba(20,33,61,0.04);
}}
.mh-eyebrow {{ font-size: .72rem; font-weight: 650; letter-spacing: .12em; text-transform: uppercase; color: {MUTED}; display:flex; align-items:center; gap:8px; }}
.mh-big {{ font-family: {FONT_DISPLAY}; font-size: 2.5rem; font-weight: 600; line-height: 1.05; margin: 10px 0 4px; }}
.mh-sub {{ color: {MUTED}; font-size: .86rem; }}
.mh-bar {{ height: 4px; border-radius: 99px; background: #EDE9E1; overflow: hidden; margin-top: 14px; }}
.mh-bar > div {{ height: 100%; border-radius: 99px; }}
.mh-pill {{ font-size: .66rem; font-weight: 650; padding: 2px 8px; border-radius: 999px; letter-spacing: .04em; text-transform: none; }}

.mh-section {{ margin: 2rem 0 .9rem; }}
.mh-section .n {{ font-size: .7rem; font-weight: 650; letter-spacing: .16em; text-transform: uppercase; color: {GOLD}; }}
.mh-section h3 {{ font-family: {FONT_DISPLAY} !important; margin: 2px 0 2px; font-size: 1.5rem; font-weight: 600; padding: 0; }}
.mh-section p {{ margin: 0; color: {MUTED}; font-size: .9rem; }}

.mh-tier {{ border-radius: 14px; padding: 20px 24px; border: 1px solid {BORDER}; display: flex; gap: 20px; align-items: center;
    background: {SURFACE}; box-shadow: 0 1px 2px rgba(20,33,61,0.04), 0 8px 24px rgba(20,33,61,0.04); }}
.mh-tier .badge {{ font-family: {FONT_DISPLAY}; font-weight: 600; font-size: 1.05rem; padding: 12px 16px; border-radius: 10px; white-space: nowrap; color: #FFFFFF; }}
.mh-tier h4 {{ font-family: {FONT_DISPLAY} !important; margin: 0 0 4px 0; font-size: 1.25rem; padding: 0; }}
.mh-tier p {{ margin: 0; color: {MUTED}; font-size: .9rem; line-height: 1.5; }}

.mh-list {{ margin: 6px 0 0; padding: 0; list-style: none; counter-reset: li; }}
.mh-list li {{ padding: 10px 0 10px 34px; position: relative; color: {TEXT}; font-size: .92rem; line-height: 1.45; border-bottom: 1px solid #F0ECE4; counter-increment: li; }}
.mh-list li:last-child {{ border-bottom: none; }}
.mh-list li:before {{ content: counter(li); position: absolute; left: 0; top: 10px; width: 22px; height: 22px; border-radius: 50%;
    background: #F4ECEE; color: {PRIMARY}; font-size: .72rem; font-weight: 700; display: flex; align-items: center; justify-content: center; }}
.mh-list.plain li {{ padding-left: 16px; }}
.mh-list.plain li:before {{ content: ''; width: 5px; height: 5px; top: 18px; background: {GOLD}; }}

.mh-path {{ display: flex; align-items: stretch; overflow-x: auto; padding: 2px 0 8px; gap: 0; }}
.mh-step {{ min-width: 180px; flex: 1; background: {SURFACE}; border: 1px solid {BORDER}; border-top: 3px solid {ACCENT};
    border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(20,33,61,0.04); }}
.mh-step .k {{ font-size: .68rem; color: {FAINT}; font-weight: 650; letter-spacing: .14em; }}
.mh-step .t {{ font-family: {FONT_DISPLAY}; font-weight: 600; font-size: 1rem; margin: 4px 0 8px; color: {TEXT}; line-height: 1.25; }}
.mh-step .m {{ font-size: .8rem; color: {MUTED}; }}
.mh-arrow {{ display: flex; align-items: center; padding: 0 8px; color: {FAINT}; }}

.mh-row {{ display: flex; justify-content: space-between; align-items: center; padding: 10px 0; border-bottom: 1px solid #F0ECE4; gap: 12px; }}
.mh-row:last-child {{ border-bottom: none; }}
.mh-row .l {{ color: {MUTED}; font-size: .88rem; }}
.mh-row .v {{ font-weight: 600; font-size: .92rem; color: {TEXT}; text-align: right; }}

.mh-note {{ border-left: 3px solid {GOLD}; background: #FBF7EE; color: #5C4A2A; border-radius: 0 10px 10px 0; padding: 10px 14px; font-size: .8rem; line-height: 1.45; }}
section[data-testid="stSidebar"] .mh-note {{ background: rgba(255,255,255,0.05); color: #CFC6B4 !important; border-left-color: {GOLD}; }}
section[data-testid="stSidebar"] .mh-note b {{ color: #F1E3C8 !important; }}
.mh-brand {{ display: flex; align-items: center; gap: 12px; padding: 4px 0 10px; }}
.mh-brand .logo {{ width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
    background: {PRIMARY}; }}
.mh-brand b {{ font-family: {FONT_DISPLAY}; font-size: 1.4rem; font-weight: 600; color: #FFFFFF; display: block; line-height: 1.1; }}
.mh-brand small {{ display: block; color: #A9AEBD; font-size: .6rem; font-weight: 600; letter-spacing: .1em; white-space: nowrap; text-transform: uppercase; margin-top: 2px; }}
.mh-sidestats {{ display: flex; gap: 10px; margin: 6px 0 14px; }}
.mh-sidestats div {{ flex: 1; border: 1px solid rgba(255,255,255,0.12); border-radius: 10px; padding: 10px 12px; }}
.mh-sidestats span {{ display: block; font-size: .66rem; letter-spacing: .12em; text-transform: uppercase; color: #A9AEBD; font-weight: 600; }}
.mh-sidestats b {{ font-family: {FONT_DISPLAY}; font-size: 1.2rem; color: #FFFFFF; font-weight: 600; }}
.mh-foot {{ text-align: center; color: {FAINT}; font-size: .78rem; margin-top: 3rem; padding-top: 1.2rem; border-top: 1px solid {BORDER}; }}
.mh-badge {{ font-size: .64rem; font-weight: 700; letter-spacing: .1em; padding: 3px 8px; border-radius: 999px; background: #EEF4EF; color: {RISK_LOW}; border: 1px solid rgba(62,124,89,.3); }}
.mh-empty {{ color: {MUTED}; padding: 48px 0; text-align: center; font-size: .95rem; }}

/* ---------- motion ---------- */
@keyframes mhFadeUp {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes mhPulse {{ 0%,100% {{ box-shadow: 0 0 0 0 rgba(122,35,51,.35); }} 50% {{ box-shadow: 0 0 0 8px rgba(122,35,51,0); }} }}
@keyframes mhGrow {{ from {{ width: 0; }} }}
.mh-card, .mh-tier, .mh-step, .mh-brief, div[data-testid="stPlotlyChart"], div[data-testid="stMetric"] {{ animation: mhFadeUp .45s ease both; }}
.mh-card, .mh-step, div[data-testid="stMetric"] {{ transition: transform .18s ease, box-shadow .18s ease; }}
.mh-card:hover, .mh-step:hover, div[data-testid="stMetric"]:hover {{ transform: translateY(-2px); box-shadow: 0 2px 4px rgba(20,33,61,.05), 0 14px 32px rgba(20,33,61,.08); }}
.mh-bar > div {{ animation: mhGrow .9s cubic-bezier(.2,.7,.2,1) both; }}

/* ---------- clinical brief ---------- */
.mh-brief {{ background: linear-gradient(135deg, #FFFFFF 0%, #FBF7F2 100%); border: 1px solid {BORDER}; border-radius: 18px; padding: 26px 30px;
    box-shadow: 0 1px 2px rgba(20,33,61,0.04), 0 12px 32px rgba(20,33,61,0.06); position: relative; overflow: hidden; }}
.mh-brief:before {{ content: ''; position: absolute; inset: 0 auto 0 0; width: 5px; background: linear-gradient(180deg, {PRIMARY}, {GOLD}); }}
.mh-brief .top {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }}
.mh-brief .live {{ display: inline-flex; align-items: center; gap: 8px; font-size: .72rem; font-weight: 650; letter-spacing: .14em; text-transform: uppercase; color: {PRIMARY}; }}
.mh-brief .live i {{ width: 8px; height: 8px; border-radius: 50%; background: {PRIMARY}; animation: mhPulse 2s infinite; }}
.mh-brief p.lead {{ font-family: {FONT_DISPLAY}; font-size: 1.32rem; line-height: 1.5; color: {TEXT}; margin: 14px 0 6px; font-weight: 500; }}
.mh-brief p.lead b {{ color: {PRIMARY}; font-weight: 600; }}
.mh-chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
.mh-chip {{ display: inline-flex; align-items: center; gap: 6px; font-size: .8rem; font-weight: 550; padding: 5px 12px; border-radius: 999px;
    background: #F5F1EA; color: {TEXT}; border: 1px solid {BORDER}; }}
.mh-chip i {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}

/* ---------- risk spectrum ---------- */
.mh-spectrum {{ margin: 22px 0 4px; }}
.mh-spectrum .track {{ position: relative; height: 10px; border-radius: 99px;
    background: linear-gradient(90deg, {RISK_LOW} 0%, #8FA866 18%, {RISK_MOD} 40%, {RISK_HIGH} 68%, {RISK_CRIT} 100%); }}
.mh-spectrum .pin {{ position: absolute; top: -9px; width: 28px; height: 28px; margin-left: -14px; border-radius: 50%; background: #FFFFFF;
    border: 3px solid {TEXT}; box-shadow: 0 4px 12px rgba(20,33,61,.25); transition: left .6s cubic-bezier(.2,.7,.2,1); }}
.mh-spectrum .ticks {{ display: flex; font-size: .72rem; color: {FAINT}; margin-top: 10px; letter-spacing: .04em; }}
.mh-spectrum .ticks span b {{ color: {MUTED}; font-weight: 600; }}

/* ---------- sidebar live risk ---------- */
.mh-live {{ border: 1px solid rgba(255,255,255,0.14); border-radius: 12px; padding: 14px 14px 12px; margin: 4px 0 12px; background: rgba(255,255,255,0.04); }}
.mh-live .row {{ display: flex; justify-content: space-between; align-items: baseline; }}
.mh-live span {{ font-size: .66rem; letter-spacing: .14em; text-transform: uppercase; color: #A9AEBD; font-weight: 600; }}
.mh-live b {{ font-family: {FONT_DISPLAY}; font-size: 1.7rem; color: #FFFFFF; font-weight: 600; }}
.mh-live .t {{ font-size: .78rem; font-weight: 650; padding: 2px 9px; border-radius: 999px; color: #FFFFFF; }}
.mh-live .bar {{ height: 5px; border-radius: 99px; background: rgba(255,255,255,0.1); margin-top: 10px; overflow: hidden; }}
.mh-live .bar div {{ height: 100%; border-radius: 99px; animation: mhGrow .9s ease both; }}

/* ---------- header ECG accent ---------- */
.mh-ecg {{ display: block; width: 100%; height: 34px; margin: -10px 0 4px; }}
.mh-ecg path {{ stroke-dasharray: 1600; stroke-dashoffset: 1600; animation: mhDraw 2.6s ease-out .2s forwards; }}
@keyframes mhDraw {{ to {{ stroke-dashoffset: 0; }} }}
.stTabs [role="tab"] span[data-testid="stIconMaterial"] {{ font-size: 1.1rem; color: {FAINT}; margin-right: 2px; }}
.stTabs [aria-selected="true"] span[data-testid="stIconMaterial"] {{ color: {PRIMARY}; }}

/* ---------- misc ---------- */
section[data-testid="stSidebar"] .stButton > button {{ background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.22); }}
section[data-testid="stSidebar"] .stButton > button:hover {{ background: {PRIMARY}; border-color: {PRIMARY}; }}
.mh-spectrum .ticks span {{ display: block; }}
.mh-kpi {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
.mh-kpi div {{ background: #F7F3EC; border-radius: 12px; padding: 12px 14px; }}
.mh-kpi span {{ display: block; font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; color: {MUTED}; font-weight: 650; }}
.mh-kpi b {{ font-family: {FONT_DISPLAY}; font-size: 1.45rem; font-weight: 600; }}
div[data-testid="stDialog"] div[role="dialog"] {{ border-radius: 18px; }}
</style>
"""
