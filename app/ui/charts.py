"""Plotly figure builders for every visual in the dashboard."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .theme import (
    ACCENT, BORDER, FAINT, MUTED, PINK, PRIMARY, RISK_CRIT, RISK_HIGH, RISK_LOW, RISK_MOD,
    SERIES, SURFACE_2, TERM_COLORS, TEXT, VIOLET, hex_to_rgba, risk_color, FONT_BODY, NEUTRAL_LOW, GOLD,
)

VAR_LABELS = {
    "blood_pressure": ("Blood pressure", "mmHg"),
    "cholesterol": ("Cholesterol", "mg/dL"),
    "glucose": ("Fasting glucose", "mg/dL"),
    "heart_rate": ("Max heart rate", "bpm"),
    "age": ("Age", "years"),
    "cardiac_risk": ("Cardiac risk", "%"),
}


def _term_palette(n: int) -> List[str]:
    base = [ACCENT, RISK_LOW, RISK_MOD, RISK_HIGH, RISK_CRIT]
    if n == 3:
        return [RISK_LOW, RISK_MOD, RISK_CRIT]
    return base[:n] if n <= len(base) else SERIES[:n]


# ------------------------------------------------------------------ triage
def risk_gauge(score: float, title: str = "Composite risk", height: int = 290) -> go.Figure:
    color = risk_color(score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number=dict(suffix="%", font=dict(size=46, family=FONT_BODY, color=color), valueformat=".1f"),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=0, tickcolor=FAINT, tickfont=dict(color=FAINT, size=10),
                      tickvals=[0, 25, 55, 80, 100]),
            bar=dict(color=color, thickness=0.28),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[
                dict(range=[0, 25], color=hex_to_rgba(RISK_LOW, 0.16)),
                dict(range=[25, 55], color=hex_to_rgba(RISK_MOD, 0.16)),
                dict(range=[55, 80], color=hex_to_rgba(RISK_HIGH, 0.16)),
                dict(range=[80, 100], color=hex_to_rgba(RISK_CRIT, 0.18)),
            ],
            threshold=dict(line=dict(color=TEXT, width=3), thickness=0.85, value=score),
        ),
    ))
    fig.update_layout(height=height, title=title, margin=dict(l=56, r=56, t=70, b=10))
    return fig


def engine_consensus(scores: Dict[str, float], height: int = 290) -> go.Figure:
    names = list(scores.keys())
    vals = list(scores.values())
    colors = [risk_color(v) for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h", marker=dict(color=[hex_to_rgba(c, .8) for c in colors],
                                                     line=dict(color=colors, width=1.5)),
        text=[f"{v:.1f}%" for v in vals], textposition="outside",
        textfont=dict(family=FONT_BODY, color=TEXT, size=12), hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        width=0.55,
    ))
    for x0, x1, c in [(0, 25, RISK_LOW), (25, 55, RISK_MOD), (55, 80, RISK_HIGH), (80, 100, RISK_CRIT)]:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=c, opacity=0.05, line_width=0, layer="below")
    fig.update_layout(title="Engine consensus", height=height, xaxis=dict(range=[0, 112], title="Risk (%)"),
                      yaxis=dict(autorange="reversed"), margin=dict(l=10, r=20, t=48, b=56), showlegend=False)
    return fig


def vitals_radar(vitals: Dict[str, float], height: int = 330) -> go.Figure:
    """Severity index per vital: 0 = optimal, 1 = guideline 'high' cut-off, capped at 1.6."""
    sev = {
        "BP": (vitals["blood_pressure"] - 110) / (140 - 110),
        "Cholesterol": (vitals["cholesterol"] - 170) / (240 - 170),
        "Glucose": (vitals["glucose"] - 85) / (126 - 85),
        "Age": (vitals["age"] - 30) / (65 - 30),
        "HR deviation": abs(vitals["heart_rate"] - (220 - vitals["age"]) * 0.85) / 45,
    }
    keys = list(sev.keys())
    vals = [float(np.clip(v, 0, 1.6)) for v in sev.values()]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=[1] * len(keys) + [1], theta=keys + [keys[0]], mode="lines",
                                  line=dict(color=hex_to_rgba(RISK_HIGH, .7), dash="dot", width=1.5),
                                  name="Guideline cut-off", hoverinfo="skip"))
    fig.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=keys + [keys[0]], fill="toself",
                                  fillcolor=hex_to_rgba(ACCENT, .14), line=dict(color=ACCENT, width=2.2),
                                  marker=dict(size=7, color=ACCENT), name="Patient",
                                  hovertemplate="%{theta}: %{r:.2f}× cut-off<extra></extra>"))
    fig.update_layout(height=height, polar=dict(radialaxis=dict(range=[0, 1.6], tickvals=[0.5, 1, 1.5], showline=False)),
                      title="Biomarker severity profile", margin=dict(l=70, r=70, t=56, b=30),
                      legend=dict(y=-0.12, yanchor="top", x=0.5, xanchor="center"))
    return fig


def noise_experiment(sim: Dict[str, Any], height: int = 320) -> go.Figure:
    order = ["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"]
    cols = [RISK_LOW, RISK_MOD, RISK_HIGH, RISK_CRIT]
    counts = [sim["hard_category_distribution"].get(k, 0) for k in order]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58], horizontal_spacing=0.12,
                        subplot_titles=("Hard logic: category per reading", "Soft logic: fuzzy risk per reading"))
    fig.add_trace(go.Bar(x=[o.replace(" Risk", "") for o in order], y=counts, marker_color=[hex_to_rgba(c, .8) for c in cols],
                         marker_line=dict(color=cols, width=1.5), text=counts, textposition="outside",
                         hovertemplate="%{x}: %{y} readings<extra></extra>", showlegend=False), 1, 1)
    scores = np.array(sim["soft_scores"])
    fig.add_trace(go.Scatter(x=list(range(1, len(scores) + 1)), y=scores, mode="lines+markers",
                             line=dict(color=PRIMARY, width=2), marker=dict(size=5, color=[risk_color(s) for s in scores]),
                             hovertemplate="Reading %{x}: %{y:.1f}%<extra></extra>", showlegend=False), 1, 2)
    m, s = sim["soft_risk_mean"], sim["soft_risk_std"]
    fig.add_hrect(y0=m - s, y1=m + s, fillcolor=PRIMARY, opacity=0.08, line_width=0, row=1, col=2)
    fig.add_hline(y=m, line=dict(color=PRIMARY, dash="dash", width=1), row=1, col=2)
    fig.update_yaxes(title_text="Readings", row=1, col=1, range=[0, max(counts) * 1.25 + 1])
    fig.update_yaxes(title_text="Risk (%)", row=1, col=2)
    fig.update_xaxes(title_text="Simulated reading #", row=1, col=2)
    fig.update_annotations(font=dict(size=12.5, color=MUTED))
    fig.update_layout(height=height, margin=dict(l=48, r=20, t=44, b=44))
    return fig


# ------------------------------------------------------------------ fuzzy
def membership_figure(var_obj, patient_val: Optional[float], height: int = 360) -> go.Figure:
    label, unit = VAR_LABELS.get(var_obj.name, (var_obj.name, ""))
    x = var_obj.universe
    palette = _term_palette(len(var_obj.terms))
    fig = go.Figure()
    for (name, mf), c in zip(var_obj.terms.items(), palette):
        mu = mf.evaluate(x)
        fig.add_trace(go.Scatter(x=x, y=mu, name=name, mode="lines", line=dict(color=c, width=2.6),
                                 fill="tozeroy", fillcolor=hex_to_rgba(c, .08),
                                 hovertemplate=f"{name}: μ=%{{y:.2f}} at %{{x:.0f}} {unit}<extra></extra>"))
    if patient_val is not None:
        pv = float(np.clip(patient_val, var_obj.min_val, var_obj.max_val))
        fig.add_vline(x=pv, line=dict(color=TEXT, width=2, dash="dash"))
        for (name, mf), c in zip(var_obj.terms.items(), palette):
            mu = float(mf.evaluate(pv))
            if mu > 0.001:
                fig.add_trace(go.Scatter(x=[pv], y=[mu], mode="markers+text", showlegend=False,
                                         marker=dict(size=12, color=c, line=dict(color=TEXT, width=2)),
                                         text=[f"μ={mu:.2f}"], textposition="middle right",
                                         textfont=dict(family=FONT_BODY, size=11, color=c),
                                         hoverinfo="skip"))
        fig.add_annotation(x=pv, y=1.1, text=f"patient · {patient_val:.0f} {unit}", showarrow=False,
                           font=dict(color=TEXT, size=11, family=FONT_BODY), bgcolor=SURFACE_2,
                           bordercolor=BORDER, borderpad=4)
    fig.update_layout(height=height, title=f"{label} membership functions", margin=dict(r=130, b=56),
                      legend=dict(orientation="v", x=1.02, xanchor="left", y=1, yanchor="top"),
                      xaxis_title=f"{label} ({unit})", yaxis=dict(title="μ(x)", range=[-0.03, 1.2]))
    return fig


def membership_grid(fis, vitals: Dict[str, float], height: int = 250) -> go.Figure:
    names = ["blood_pressure", "cholesterol", "glucose", "heart_rate", "age"]
    fig = make_subplots(rows=1, cols=5, subplot_titles=[VAR_LABELS[n][0] for n in names], horizontal_spacing=0.035)
    for i, n in enumerate(names, start=1):
        v = fis.inputs[n]
        pal = _term_palette(len(v.terms))
        for (tname, mf), c in zip(v.terms.items(), pal):
            fig.add_trace(go.Scatter(x=v.universe, y=mf.evaluate(v.universe), mode="lines", line=dict(color=c, width=1.8),
                                     fill="tozeroy", fillcolor=hex_to_rgba(c, .06), showlegend=False,
                                     hovertemplate=f"{tname}: %{{y:.2f}}<extra></extra>"), 1, i)
        fig.add_vline(x=vitals[n], line=dict(color=TEXT, width=1.5, dash="dot"), row=1, col=i)
        fig.update_yaxes(range=[0, 1.08], showticklabels=(i == 1), row=1, col=i)
    fig.update_annotations(font=dict(size=11.5, color=MUTED))
    fig.update_layout(height=height, margin=dict(l=30, r=10, t=36, b=30))
    return fig


def aggregation_figure(fis, results: Dict[str, Dict[str, Any]], height: int = 400) -> go.Figure:
    first = next(iter(results.values()))
    z, agg = first["z_universe"], first["aggregated_curve"]
    fig = go.Figure()
    for name, mf in fis.output.terms.items():
        c = TERM_COLORS.get(name, MUTED)
        fig.add_trace(go.Scatter(x=z, y=mf.evaluate(z), name=name, mode="lines",
                                 line=dict(color=hex_to_rgba(c, .7), width=1.4, dash="dot"),
                                 hovertemplate=f"{name}: %{{y:.2f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=z, y=agg, name="Aggregated μ(z)", mode="lines", line=dict(color=ACCENT, width=3),
                             fill="tozeroy", fillcolor=hex_to_rgba(ACCENT, .14),
                             hovertemplate="z=%{x:.1f}: μ=%{y:.2f}<extra></extra>"))
    styles = {"centroid": (PRIMARY, "solid", "Centroid"), "mom": (VIOLET, "dash", "MOM"), "bisector": (GOLD, "dashdot", "Bisector")}
    for i, (method, res) in enumerate(results.items()):
        c, dash, lab = styles[method]
        fig.add_vline(x=res["risk_score"], line=dict(color=c, width=2.2, dash=dash))
        fig.add_annotation(x=res["risk_score"], y=1.08 - i * 0.075, text=f"{lab} z*={res['risk_score']:.1f}",
                           showarrow=False, font=dict(color=c, size=11, family=FONT_BODY),
                           bgcolor=SURFACE_2, bordercolor=hex_to_rgba(c, .5), borderpad=3)
    fig.update_layout(height=height, title="Mamdani implication, max-aggregation and defuzzification",
                      xaxis_title="Cardiac risk z (%)", yaxis=dict(title="μ(z)", range=[-0.03, 1.15]))
    return fig


def rule_strengths(rule_activations: List[Dict[str, Any]], height: int = 360) -> go.Figure:
    if not rule_activations:
        fig = go.Figure()
        fig.add_annotation(text="No rule fired for this patient", showarrow=False, font=dict(color=MUTED))
        fig.update_layout(height=200, xaxis_visible=False, yaxis_visible=False)
        return fig
    df = pd.DataFrame(rule_activations).sort_values("strength")
    short = [r.replace("IF ", "").replace(" THEN cardiac_risk IS ", "  ⇒  ").replace("_", " ") for r in df["rule"]]
    colors = [TERM_COLORS.get(c, MUTED) for c in df["consequent"]]
    fig = go.Figure(go.Bar(x=df["strength"], y=short, orientation="h",
                           marker=dict(color=[hex_to_rgba(c, .75) for c in colors], line=dict(color=colors, width=1.2)),
                           text=[f"α={s:.2f}" for s in df["strength"]], textposition="outside",
                           textfont=dict(family=FONT_BODY, size=11), customdata=df["rationale"],
                           hovertemplate="α=%{x:.3f}<br>%{customdata}<extra></extra>"))
    fig.update_layout(height=max(height, 70 + 34 * len(df)), title="Fired rules · firing strength α (min T-norm / max S-norm)",
                      xaxis=dict(range=[0, 1.15], title="α"), yaxis=dict(tickfont=dict(size=11, color=TEXT)),
                      margin=dict(l=10, r=20, t=48, b=40))
    return fig


def risk_surface(bp_grid, chol_grid, z, patient_bp: float, patient_chol: float, patient_z: float, height: int = 520) -> go.Figure:
    colorscale = [[0, RISK_LOW], [0.3, "#8FA866"], [0.55, RISK_MOD], [0.78, RISK_HIGH], [1, RISK_CRIT]]
    fig = go.Figure(go.Surface(x=bp_grid, y=chol_grid, z=z, colorscale=colorscale, cmin=0, cmax=100, opacity=0.95,
                               contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1)),
                               colorbar=dict(title="Risk %", thickness=12, len=0.7, tickfont=dict(color=MUTED)),
                               hovertemplate="BP %{x:.0f} · Chol %{y:.0f} → %{z:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter3d(x=[patient_bp], y=[patient_chol], z=[patient_z + 2], mode="markers",
                               marker=dict(size=8, color=TEXT, line=dict(color=SURFACE_2, width=3)),
                               hovertemplate="Current patient<extra></extra>", showlegend=False))
    axis = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(20,33,61,0.10)", color=MUTED, showbackground=True)
    fig.update_layout(height=height, title="Fuzzy control surface: risk vs blood pressure × cholesterol",
                      scene=dict(xaxis=dict(title="BP (mmHg)", **axis), yaxis=dict(title="Chol (mg/dL)", **axis),
                                 zaxis=dict(title="Risk %", range=[0, 100], **axis),
                                 camera=dict(eye=dict(x=1.35, y=-1.3, z=0.75))),
                      margin=dict(l=0, r=0, t=48, b=0))
    return fig


def mamdani_vs_sugeno(mamdani: float, sugeno0: float, sugeno1: float, height: int = 260) -> go.Figure:
    names = ["Mamdani (centroid)", "Sugeno 0-order", "Sugeno 1st-order"]
    vals = [mamdani, sugeno0, sugeno1]
    fig = go.Figure(go.Bar(x=names, y=vals, marker=dict(color=[hex_to_rgba(c, .8) for c in (PRIMARY, ACCENT, VIOLET)]),
                           text=[f"{v:.1f}%" for v in vals], textposition="outside",
                           textfont=dict(family=FONT_BODY), width=0.5))
    fig.update_layout(height=height, yaxis=dict(range=[0, 110], title="Risk (%)"), title="Inference engine comparison",
                      margin=dict(l=48, r=20, t=48, b=36))
    return fig


def anfis_diagram(height: int = 330) -> go.Figure:
    layers = [
        ("Inputs", ["BP", "Chol", "Age"], MUTED),
        ("L1 · Fuzzify", ["A₁", "A₂", "B₁", "B₂", "C₁", "C₂"], PRIMARY),
        ("L2 · Rules Π", ["w₁", "w₂", "w₃", "w₄"], ACCENT),
        ("L3 · Normalise N", ["w̄₁", "w̄₂", "w̄₃", "w̄₄"], VIOLET),
        ("L4 · Consequent", ["w̄₁f₁", "w̄₂f₂", "w̄₃f₃", "w̄₄f₄"], RISK_MOD),
        ("L5 · Σ", ["ŷ"], RISK_HIGH),
    ]
    xs, pos = np.linspace(0, 1, len(layers)), []
    fig = go.Figure()
    for li, (_, nodes, _) in enumerate(layers):
        ys = np.linspace(0.1, 0.9, len(nodes)) if len(nodes) > 1 else [0.5]
        pos.append([(xs[li], y) for y in ys])
    for li in range(len(layers) - 1):
        a, b = pos[li], pos[li + 1]
        for i, (x0, y0) in enumerate(a):
            for j, (x1, y1) in enumerate(b):
                if li == 0 and j // 2 != i:
                    continue
                if li in (2, 3) and i != j:
                    if li == 2:
                        pass  # normalisation is fully connected
                    else:
                        continue
                fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                                         line=dict(color="rgba(20,33,61,0.12)", width=1)))
    for li, (title, nodes, c) in enumerate(layers):
        xs_, ys_ = zip(*pos[li])
        fig.add_trace(go.Scatter(x=xs_, y=ys_, mode="markers+text", text=nodes, textposition="middle center",
                                 textfont=dict(size=10, color=TEXT, family=FONT_BODY), hoverinfo="skip", showlegend=False,
                                 marker=dict(size=30, color=hex_to_rgba(c, .22), line=dict(color=c, width=1.8),
                                             symbol="square" if li in (2, 3) else "circle")))
        fig.add_annotation(x=xs[li], y=1.04, text=title, showarrow=False, font=dict(size=11, color=c))
    fig.update_layout(height=height, xaxis=dict(visible=False, range=[-0.06, 1.06]),
                      yaxis=dict(visible=False, range=[0, 1.1]), margin=dict(l=10, r=10, t=20, b=10))
    return fig


# ------------------------------------------------------------------ search
def search_comparison(results: List[Dict[str, Any]], height: int = 330) -> go.Figure:
    names = [r["algorithm"].replace(" (Optimal)", "").replace("Steepest-Ascent ", "") for r in results]
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Financial cost ($)", "Discomfort index", "Nodes expanded"),
                        horizontal_spacing=0.08)
    cols = [ACCENT, GOLD, VIOLET]
    for ci, key in enumerate(["total_dollar_cost", "total_discomfort", "nodes_expanded"], start=1):
        vals = [r[key] for r in results]
        fig.add_trace(go.Bar(x=names, y=vals, marker=dict(color=[hex_to_rgba(c, .8) for c in cols], line=dict(color=cols, width=1.2)),
                             text=[f"{v:,.0f}" if key != "total_discomfort" else f"{v:.1f}" for v in vals],
                             textposition="outside", textfont=dict(family=FONT_BODY, size=11), showlegend=False), 1, ci)
        fig.update_yaxes(range=[0, max(vals + [1]) * 1.25], row=1, col=ci)
    fig.update_annotations(font=dict(size=12, color=MUTED))
    fig.update_xaxes(tickfont=dict(size=10.5))
    fig.update_layout(height=height, margin=dict(l=40, r=16, t=40, b=40))
    return fig


def astar_trace(trace: List[Dict[str, Any]], target: float, height: int = 340) -> go.Figure:
    df = pd.DataFrame(trace)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df["step"], y=df["g"], name="g(n) path cost", mode="lines", line=dict(color=ACCENT, width=2),
                             stackgroup="cost"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df["step"], y=df["h"], name="h(n) heuristic", mode="lines", line=dict(color=VIOLET, width=2),
                             stackgroup="cost"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df["step"], y=df["entropy"], name="entropy H(n)", mode="lines+markers",
                             line=dict(color=RISK_MOD, width=2, dash="dot"), marker=dict(size=4)), secondary_y=True)
    fig.add_hline(y=target, line=dict(color=RISK_MOD, width=1, dash="dash"), secondary_y=True,
                  annotation_text=f"τ = {target:.2f}", annotation_font_color=RISK_MOD)
    fig.update_yaxes(title_text="f(n) = g + h", secondary_y=False)
    fig.update_yaxes(title_text="Entropy (bits)", secondary_y=True, range=[0, 1.05], showgrid=False)
    fig.update_layout(height=height, title="A* expansion trace (stacked f = g + h)", xaxis_title="Expansion #")
    return fig


def entropy_waterfall(steps: List[Dict[str, Any]], initial: float, target: float, height: int = 320) -> go.Figure:
    import textwrap
    labels = ["Prior"] + ["<br>".join(textwrap.wrap(s["name"].split(" (")[0], 14)) for s in steps]
    values = [initial] + [s["entropy"] for s in steps]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=labels, y=values, mode="lines+markers+text", line=dict(color=PRIMARY, width=3, shape="hv"),
                             marker=dict(size=10, color=[risk_color(v * 100) for v in values],
                                         line=dict(color=TEXT, width=1.5)),
                             text=[f"{v:.3f}" for v in values], textposition="top center",
                             textfont=dict(family=FONT_BODY, size=11), fill="tozeroy",
                             fillcolor=hex_to_rgba(PRIMARY, .1), hovertemplate="%{x}: H=%{y:.3f} bits<extra></extra>"))
    fig.add_hline(y=target, line=dict(color=RISK_MOD, dash="dash"), annotation_text="target τ",
                  annotation_font_color=RISK_MOD)
    fig.update_layout(height=height, title="Diagnostic uncertainty along the A* pathway",
                      yaxis=dict(title="Shannon entropy (bits)", range=[0, 1.12]))
    return fig


# ------------------------------------------------------------------ neural network
def network_diagram(mlp, activations: List[np.ndarray], feature_names: List[str], height: int = 430) -> go.Figure:
    sizes = [mlp.input_dim, mlp.h1_dim, mlp.h2_dim, 1]
    weights = [mlp.W1, mlp.W2, mlp.W3]
    xs = [0.0, 0.36, 0.7, 1.0]
    pos = [[(xs[l], y) for y in (np.linspace(0.04, 0.96, n) if n > 1 else [0.5])] for l, n in enumerate(sizes)]
    fig = go.Figure()
    for l, W in enumerate(weights):
        wmax = np.abs(W).max() + 1e-9
        for i, (x0, y0) in enumerate(pos[l]):
            for j, (x1, y1) in enumerate(pos[l + 1]):
                w = W[i, j]
                if abs(w) / wmax < 0.18:
                    continue
                c = ACCENT if w > 0 else RISK_HIGH
                fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                                         line=dict(color=hex_to_rgba(c, 0.08 + 0.5 * abs(w) / wmax), width=0.6 + 2.2 * abs(w) / wmax)))
    titles = ["Input (5)", "Hidden 1 · ReLU (16)", "Hidden 2 · ReLU (8)", "Output · σ"]
    for l, act in enumerate(activations):
        a = np.asarray(act).flatten()
        norm = a / (np.abs(a).max() + 1e-9) if l < 3 else a
        xs_, ys_ = zip(*pos[l])
        labels = feature_names if l == 0 else ([f"{a[0]*100:.0f}%"] if l == 3 else None)
        fig.add_trace(go.Scatter(
            x=xs_, y=ys_, mode="markers+text" if labels else "markers", text=labels,
            textposition="middle left" if l == 0 else "middle right",
            textfont=dict(size=11, color=TEXT, family=FONT_BODY), showlegend=False,
            marker=dict(size=24 if l in (0, 3) else 16, color=np.abs(norm), cmin=0, cmax=1,
                        colorscale=[[0, NEUTRAL_LOW], [0.5, hex_to_rgba(ACCENT, .55)], [1, ACCENT]],
                        line=dict(color="rgba(20,33,61,.35)", width=1)),
            customdata=a, hovertemplate="activation %{customdata:.3f}<extra></extra>"))
        fig.add_annotation(x=xs[l], y=1.07, text=titles[l], showarrow=False, font=dict(size=11, color=MUTED))
    fig.update_layout(height=height, xaxis=dict(visible=False, range=[-0.2, 1.12]),
                      yaxis=dict(visible=False, range=[-0.04, 1.12]), margin=dict(l=10, r=10, t=10, b=10))
    return fig


def confusion_matrix(cm: Dict[str, int], height: int = 340) -> go.Figure:
    z = [[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]]
    text = [[f"TN<br><b>{cm['TN']}</b>", f"FP<br><b>{cm['FP']}</b>"], [f"FN<br><b>{cm['FN']}</b>", f"TP<br><b>{cm['TP']}</b>"]]
    fig = go.Figure(go.Heatmap(z=z, x=["Pred. healthy", "Pred. disease"], y=["Actual healthy", "Actual disease"],
                               text=text, texttemplate="%{text}", textfont=dict(size=15, family=FONT_BODY),
                               colorscale=[[0, NEUTRAL_LOW], [1, ACCENT]], showscale=False, xgap=4, ygap=4,
                               hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
    fig.update_layout(height=height, title="Test-set confusion matrix", yaxis=dict(autorange="reversed"))
    return fig


def roc_curve(roc: Dict[str, List[float]], auc: float, height: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=FAINT, dash="dash"), name="Chance"))
    fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=PRIMARY, width=3, shape="hv"),
                             fill="tozeroy", fillcolor=hex_to_rgba(PRIMARY, .12), name=f"MLP (AUC {auc:.3f})",
                             hovertemplate="FPR %{x:.2f} · TPR %{y:.2f}<extra></extra>"))
    fig.update_layout(height=height, title="ROC curve", xaxis=dict(title="False positive rate", range=[0, 1]),
                      yaxis=dict(title="True positive rate", range=[0, 1.02]))
    return fig


def training_curves(history: List[Dict[str, float]], height: int = 340) -> go.Figure:
    df = pd.DataFrame(history)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["train_loss"], name="Train BCE", line=dict(color=PRIMARY, width=2.2)))
    if "val_loss" in df:
        fig.add_trace(go.Scatter(x=df["epoch"], y=df["val_loss"], name="Val BCE", line=dict(color=RISK_CRIT, width=2.2, dash="dot")))
    if "val_acc" in df:
        fig.add_trace(go.Scatter(x=df["epoch"], y=df["val_acc"] * 100, name="Val accuracy", line=dict(color=VIOLET, width=1.6)),
                      secondary_y=True)
    fig.update_yaxes(title_text="Loss", secondary_y=False)
    fig.update_yaxes(title_text="Accuracy (%)", secondary_y=True, showgrid=False, range=[40, 100])
    fig.update_layout(height=height, title="Backpropagation convergence", xaxis_title="Epoch")
    return fig


# ------------------------------------------------------------------ optimisation
def ga_convergence(history: List[Dict[str, Any]], height: int = 340) -> go.Figure:
    df = pd.DataFrame(history)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=df["generation"], y=df["num_features_selected"], name="Genes active (best)",
                         marker_color=hex_to_rgba(VIOLET, .35)), secondary_y=True)
    fig.add_trace(go.Scatter(x=df["generation"], y=df["avg_fitness"], name="Mean fitness", line=dict(color=ACCENT, dash="dot", width=2)))
    fig.add_trace(go.Scatter(x=df["generation"], y=df["best_fitness"], name="Best fitness", mode="lines+markers",
                             line=dict(color=PRIMARY, width=3), marker=dict(size=6)))
    fig.update_yaxes(title_text="Fitness", secondary_y=False)
    fig.update_yaxes(title_text="Features", secondary_y=True, showgrid=False, range=[0, 14], dtick=2)
    fig.update_layout(height=height, title="Genetic algorithm convergence", xaxis_title="Generation")
    return fig


def chromosome_strip(chromosome: List[int], names: List[str], height: int = 130) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=[chromosome], x=names, y=["gene"], colorscale=[[0, NEUTRAL_LOW], [1, ACCENT]],
                               showscale=False, xgap=5, text=[["1" if g else "0" for g in chromosome]], texttemplate="%{text}",
                               textfont=dict(family=FONT_BODY, size=14), hovertemplate="%{x}: %{z}<extra></extra>"))
    fig.update_layout(height=height, yaxis=dict(visible=False), margin=dict(l=10, r=10, t=10, b=40))
    return fig


def pso_convergence(curve: List[Dict[str, float]], baseline: float, height: int = 340) -> go.Figure:
    df = pd.DataFrame(curve)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df["iteration"], y=df["gbest_rmse"], name="gBest RMSE", mode="lines+markers",
                             line=dict(color=RISK_MOD, width=3, shape="hv"), marker=dict(size=6)))
    fig.add_hline(y=baseline, line=dict(color=FAINT, dash="dash"), annotation_text=f"baseline {baseline:.1f}",
                  annotation_font_color=MUTED)
    fig.add_trace(go.Scatter(x=df["iteration"], y=df["inertia_weight"], name="Inertia w(t)", line=dict(color=VIOLET, dash="dot")),
                  secondary_y=True)
    fig.update_yaxes(title_text="RMSE", secondary_y=False)
    fig.update_yaxes(title_text="w", secondary_y=True, showgrid=False, range=[0, 1])
    fig.update_layout(height=height, title="Particle swarm convergence", xaxis_title="Iteration")
    return fig


def mf_overlay(default_var, tuned_var, height: int = 320) -> go.Figure:
    label, unit = VAR_LABELS[default_var.name]
    fig = go.Figure()
    pal = _term_palette(len(default_var.terms))
    for (name, mf), c in zip(default_var.terms.items(), pal):
        fig.add_trace(go.Scatter(x=default_var.universe, y=mf.evaluate(default_var.universe), name=f"{name} (default)",
                                 line=dict(color=hex_to_rgba(c, .45), width=1.5, dash="dot"), showlegend=False))
    for (name, mf), c in zip(tuned_var.terms.items(), pal):
        fig.add_trace(go.Scatter(x=tuned_var.universe, y=mf.evaluate(tuned_var.universe), name=name,
                                 line=dict(color=c, width=2.6), fill="tozeroy", fillcolor=hex_to_rgba(c, .06)))
    fig.update_layout(height=height, title=f"{label}: tuned (solid) vs default (dotted)", xaxis_title=f"{label} ({unit})",
                      yaxis=dict(title="μ", range=[-0.03, 1.1]), margin=dict(r=120, b=56),
                      legend=dict(orientation="v", x=1.02, xanchor="left", y=1, yanchor="top"))
    return fig


# ------------------------------------------------------------------ dataset
def cohort_scatter(df: pd.DataFrame, patient: Optional[Dict[str, float]] = None, height: int = 400) -> go.Figure:
    fig = go.Figure()
    for tgt, name, c in [(0, "Healthy", RISK_LOW), (1, "Heart disease", RISK_CRIT)]:
        d = df[df["target"] == tgt]
        fig.add_trace(go.Scatter(x=d["trestbps"], y=d["chol"], mode="markers", name=name,
                                 marker=dict(size=8 + (d["age"] - 29) / 8, color=hex_to_rgba(c, .55), line=dict(color=c, width=1)),
                                 customdata=d[["age", "thalach"]].values,
                                 hovertemplate="BP %{x} · Chol %{y}<br>age %{customdata[0]} · HRmax %{customdata[1]}<extra></extra>"))
    fig.add_vline(x=140, line=dict(color=RISK_HIGH, dash="dash", width=1), annotation_text="140 mmHg",
                  annotation_font_color=RISK_HIGH)
    fig.add_hline(y=240, line=dict(color=VIOLET, dash="dash", width=1), annotation_text="240 mg/dL",
                  annotation_font_color=VIOLET)
    if patient:
        fig.add_trace(go.Scatter(x=[patient["blood_pressure"]], y=[patient["cholesterol"]], mode="markers", name="Current patient",
                                 marker=dict(size=18, symbol="star", color=TEXT, line=dict(color=PRIMARY, width=2))))
    fig.update_layout(height=height, title="Resting BP vs cholesterol (marker size ∝ age)", xaxis_title="Resting BP (mmHg)",
                      yaxis_title="Cholesterol (mg/dL)")
    return fig


def feature_distribution(df: pd.DataFrame, col: str, label: str, height: int = 400) -> go.Figure:
    fig = go.Figure()
    for tgt, name, c in [(0, "Healthy", RISK_LOW), (1, "Heart disease", RISK_CRIT)]:
        fig.add_trace(go.Violin(x=df[df["target"] == tgt][col], name=name, orientation="h", side="positive",
                                line_color=c, fillcolor=hex_to_rgba(c, .25), points="all", pointpos=-0.5, jitter=0.35,
                                marker=dict(size=3, color=hex_to_rgba(c, .5)), meanline_visible=True, width=1.6))
    fig.update_layout(height=height, title=f"{label} by diagnosis", xaxis_title=label, violingap=0.05, showlegend=False)
    return fig


def correlation_heatmap(df: pd.DataFrame, height: int = 460) -> go.Figure:
    corr = df.corr(numeric_only=True)
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, zmin=-1, zmax=1,
                               colorscale=[[0, RISK_CRIT], [0.5, "#FAF8F4"], [1, ACCENT]], xgap=2, ygap=2,
                               text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(size=9),
                               colorbar=dict(thickness=10, tickfont=dict(color=MUTED)),
                               hovertemplate="%{x} × %{y}: %{z:.2f}<extra></extra>"))
    fig.update_layout(height=height, title="Feature correlation matrix", yaxis=dict(autorange="reversed"))
    return fig


# ------------------------------------------------------------------ insights
def whatif_waterfall(base: float, steps: List[tuple], final: float, height: int = 380) -> go.Figure:
    labels = ["Current"] + [s[0] for s in steps] + ["Projected"]
    measures = ["absolute"] + ["relative"] * len(steps) + ["total"]
    values = [base] + [s[1] for s in steps] + [final]
    fig = go.Figure(go.Waterfall(
        x=labels, y=values, measure=measures, connector=dict(line=dict(color="rgba(20,33,61,.2)", dash="dot")),
        decreasing=dict(marker=dict(color=hex_to_rgba(RISK_LOW, .85))),
        increasing=dict(marker=dict(color=hex_to_rgba(RISK_CRIT, .85))),
        totals=dict(marker=dict(color=hex_to_rgba(ACCENT, .9))),
        text=[f"{base:.1f}%"] + [f"{d:+.1f}" for _, d in steps] + [f"{final:.1f}%"], textposition="outside",
        textfont=dict(family=FONT_BODY, size=12), hovertemplate="%{x}: %{text}<extra></extra>",
    ))
    fig.update_layout(height=height, title="Projected composite risk after each intervention",
                      yaxis=dict(title="Composite risk (%)", range=[0, max(values[0], final) * 1.25 + 5]), showlegend=False,
                      margin=dict(b=60))
    return fig


def sensitivity_tornado(rows: List[tuple], base: float, height: int = 380) -> go.Figure:
    rows = sorted(rows, key=lambda r: abs(r[2] - r[1]))
    names = [r[0] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=[r[1] - base for r in rows], base=base, orientation="h", name="−10% input",
                         marker_color=hex_to_rgba(RISK_LOW, .8), hovertemplate="%{y} −10%%: %{x:+.1f}<extra></extra>"))
    fig.add_trace(go.Bar(y=names, x=[r[2] - base for r in rows], base=base, orientation="h", name="+10% input",
                         marker_color=hex_to_rgba(RISK_CRIT, .8), hovertemplate="%{y} +10%%: %{x:+.1f}<extra></extra>"))
    fig.add_vline(x=base, line=dict(color=TEXT, width=1.5))
    fig.update_layout(height=height, barmode="overlay", title="Sensitivity: risk change for a ±10% shift in each vital",
                      xaxis_title="Composite risk (%)", bargap=0.35)
    return fig


def outcome_donut(pos: int, neg: int, height: int = 300) -> go.Figure:
    rate = pos / max(1, pos + neg) * 100
    fig = go.Figure(go.Pie(values=[pos, neg], labels=["Heart disease", "Healthy"], hole=0.72, sort=False,
                           marker=dict(colors=[RISK_CRIT, hex_to_rgba(RISK_LOW, .75)], line=dict(color="#FFFFFF", width=3)),
                           textinfo="none", hovertemplate="%{label}: %{value}<extra></extra>"))
    fig.add_annotation(text=f"<b>{rate:.0f}%</b><br><span style='font-size:11px;color:{MUTED}'>had disease</span>",
                       showarrow=False, font=dict(size=26, family=FONT_BODY, color=TEXT))
    fig.update_layout(height=height, title="Outcome among similar patients", margin=dict(l=10, r=10, t=52, b=50))
    return fig


def register_compare(df: pd.DataFrame, height: int = 360) -> go.Figure:
    fig = go.Figure()
    for col, c in [("Fuzzy", ACCENT), ("Neural net", VIOLET), ("Composite", PRIMARY)]:
        fig.add_trace(go.Bar(x=df["Patient"], y=df[col], name=col, marker_color=hex_to_rgba(c, .85),
                             hovertemplate=f"{col}: %{{y:.1f}}%<extra></extra>"))
    for y0, y1, c in [(0, 25, RISK_LOW), (25, 55, RISK_MOD), (55, 80, RISK_HIGH), (80, 100, RISK_CRIT)]:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=c, opacity=0.05, line_width=0, layer="below")
    fig.update_layout(height=height, barmode="group", title="Patient register comparison",
                      yaxis=dict(title="Risk (%)", range=[0, 105]), bargap=0.62 if len(df) < 3 else 0.3, bargroupgap=0.08)
    return fig
