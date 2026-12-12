"""
Aortica · Cardiovascular Intelligence
Intelligent clinical decision support for cardiovascular risk

Run from the project root:   streamlit run app/app.py
"""

import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
for p in (PROJECT_ROOT, APP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import streamlit as st

from src.agents.diagnostic_agent import PEASSpecification, SoftVsHardComputingBenchmark, UtilityBasedDiagnosticAgent
from src.fuzzy.mamdani_fis import MamdaniFIS
from src.fuzzy.sugeno_fis import SugenoFIS
from src.models.mlp_classifier import train_mlp_on_dataset
from src.optimization.genetic_selector import GeneticFeatureSelector
from src.optimization.pso_tuner import ParticleSwarmTuner
from src.search.astar_pathway import ClinicalPathwaySearch

from ui import charts
from ui import components as ui
from ui.theme import (
    ACCENT, GLOBAL_CSS, MUTED, PLOTLY_CONFIG, PRIMARY, RISK_CRIT, RISK_HIGH, RISK_LOW, RISK_MOD, VIOLET,
    GOLD, PRODUCT_NAME, PRODUCT_TAGLINE, register_plotly_template, risk_color, risk_label,
)

st.set_page_config(page_title=f"{PRODUCT_NAME} · {PRODUCT_TAGLINE}", page_icon=str(PROJECT_ROOT / "assets" / "logo_mark.png"),
                   layout="wide", initial_sidebar_state="expanded")
register_plotly_template()
ui.html(GLOBAL_CSS)


def plot(fig, key=None):
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key, theme=None)


# =====================================================================================
# Cached resources
# =====================================================================================
@st.cache_resource(show_spinner="Training the backpropagation network…")
def load_system():
    mlp, metrics, df = train_mlp_on_dataset(csv_path=str(PROJECT_ROOT / "data" / "heart.csv"), epochs=150)
    return mlp, metrics, df, MamdaniFIS(), UtilityBasedDiagnosticAgent()


@st.cache_data(show_spinner=False)
def risk_surface_grid(glucose: float, heart_rate: float, age: float, n: int = 23):
    fis = MamdaniFIS()
    bps = np.linspace(90, 210, n)
    chols = np.linspace(130, 380, n)
    z = np.zeros((n, n))
    for i, c in enumerate(chols):
        for j, b in enumerate(bps):
            z[i, j] = fis.compute({"blood_pressure": b, "cholesterol": c, "glucose": glucose,
                                   "heart_rate": heart_rate, "age": age})["risk_score"]
    return bps, chols, z


mlp_model, eval_metrics, heart_df, fis, agent = load_system()

# =====================================================================================
# Sidebar · patient intake
# =====================================================================================
PRESETS = {
    "Healthy young athlete": dict(bp=110, chol=155, glu=82, hr=160, age=26),
    "Borderline metabolic": dict(bp=135, chol=225, glu=115, hr=140, age=52),
    "Stage-2 hypertensive diabetic": dict(bp=158, chol=255, glu=145, hr=125, age=66),
    "Hypertensive emergency": dict(bp=190, chol=310, glu=180, hr=175, age=72),
    "Custom patient": dict(bp=142, chol=238, glu=118, hr=145, age=58),
}
SLIDER_KEYS = {"bp": "in_bp", "chol": "in_chol", "glu": "in_glu", "hr": "in_hr", "age": "in_age"}


def apply_preset(announce: bool = True):
    vals = PRESETS[st.session_state["preset"]]
    for k, key in SLIDER_KEYS.items():
        st.session_state[key] = vals[k]
    if announce:
        st.toast(f"Loaded case: {st.session_state['preset']}")


if "in_bp" not in st.session_state:
    st.session_state["preset"] = "Custom patient"
    apply_preset(announce=False)

with st.sidebar:
    ui.brand()
    st.markdown("#### Patient profile")
    st.selectbox("Clinical case", list(PRESETS.keys()), key="preset", on_change=apply_preset)
    st.slider("Resting systolic BP · mmHg", 70, 220, key="in_bp")
    st.slider("Total cholesterol · mg/dL", 100, 400, key="in_chol")
    st.slider("Fasting glucose · mg/dL", 60, 280, key="in_glu")
    st.slider("Max heart rate · bpm", 50, 220, key="in_hr")
    st.slider("Age · years", 20, 95, key="in_age")
    st.divider()
    live_slot = st.empty()
    ui.side_stats([("Cohort", f"{len(heart_df)}"), ("Accuracy", f"{eval_metrics['accuracy']*100:.0f}%"),
                   ("AUC", f"{eval_metrics['roc_auc']:.2f}")])
    about_clicked = st.button("About the methodology", icon=":material/info:", width="stretch")
    ui.disclaimer()

vitals = {
    "blood_pressure": float(st.session_state.in_bp),
    "cholesterol": float(st.session_state.in_chol),
    "glucose": float(st.session_state.in_glu),
    "heart_rate": float(st.session_state.in_hr),
    "age": float(st.session_state.in_age),
}

# =====================================================================================
# Run every engine once per rerun
# =====================================================================================
fuzzy_res = fis.compute(vitals)
ann_x = np.array([[vitals["age"], vitals["blood_pressure"], vitals["cholesterol"],
                   1.0 if vitals["glucose"] > 120 else 0.0, vitals["heart_rate"]]])
mlp_prob = float(mlp_model.predict_proba(ann_x)[0]) * 100.0
fuzzified = fis.fuzzify_all(vitals)
sugeno1 = SugenoFIS(order=1).compute(vitals, fuzzified)["risk_score"]
sugeno0 = SugenoFIS(order=0).compute(vitals, fuzzified)["risk_score"]
action = agent.diagnose_and_act(vitals, mlp_model)
tier_num = int(action.triage_tier.split(":")[0].split()[-1])
composite = action.risk_score
fr = fuzzy_res["risk_score"]

catalog = agent.search_engine.test_catalog


def mlp_for(v):
    x = np.array([[v["age"], v["blood_pressure"], v["cholesterol"], 1.0 if v["glucose"] > 120 else 0.0, v["heart_rate"]]])
    return float(mlp_model.predict_proba(x)[0]) * 100.0


def composite_for(v):
    return 0.6 * fis.compute(v)["risk_score"] + 0.4 * mlp_for(v)


VITAL_NAMES = {"blood_pressure": "Blood pressure", "cholesterol": "Cholesterol", "glucose": "Fasting glucose",
               "heart_rate": "Max heart rate", "age": "Age"}
sensitivity = []
for key, name in VITAL_NAMES.items():
    lo, hi = dict(vitals), dict(vitals)
    lo[key] *= 0.9
    hi[key] *= 1.1
    sensitivity.append((name, composite_for(lo), composite_for(hi)))
top_driver = max(sensitivity, key=lambda r: abs(r[2] - r[1]))[0]

with live_slot.container():
    ui.live_risk(composite, risk_label(composite), risk_color(composite))


@st.dialog("About Aortica", width="large")
def methodology_dialog():
    st.markdown(
        "**Aortica** combines four reasoning engines into one clinical decision-support workflow:\n\n"
        "1. **Mamdani fuzzy inference**: 16 guideline-based rules turn vitals into a graded risk score.\n"
        "2. **Neural network**: a 5-16-8-1 network built from scratch in NumPy and trained with backpropagation on the UCI Cleveland cohort.\n"
        "3. **Utility-based agent**: weighs certainty against cost, discomfort and residual risk to assign a triage tier.\n"
        "4. **A\\* search**: finds the cheapest sequence of investigations that reaches a target diagnostic certainty.\n\n"
        "A **genetic algorithm** selects compact biomarker panels, and **particle swarm optimisation** tunes the fuzzy membership boundaries.")
    st.latex(r"\text{Composite} = 0.6\,R_{fuzzy} + 0.4\,P_{MLP}")
    ui.disclaimer()


if about_clicked:
    methodology_dialog()


def pathway_steps(path, prior_prob):
    p = float(np.clip(prior_prob, 1e-6, 1 - 1e-6))
    h = float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))
    steps = []
    for name in path:
        t = catalog[name]
        h *= (1 - t.entropy_reduction)
        steps.append(dict(name=name, cost=t.cost_dollars, discomfort=t.discomfort_score, entropy=h))
    return steps


def binary_entropy(p):
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))


def vital_status():
    bp, ch, gl, hr, age = (vitals[k] for k in ("blood_pressure", "cholesterol", "glucose", "heart_rate", "age"))
    rows = []
    rows.append(("Systolic BP", f"{bp:.0f} mmHg",
                 *(("Crisis", RISK_CRIT) if bp >= 180 else ("Stage 2", RISK_HIGH) if bp >= 140 else
                   ("Elevated", RISK_MOD) if bp >= 120 else ("Normal", RISK_LOW))))
    rows.append(("Total cholesterol", f"{ch:.0f} mg/dL",
                 *(("High", RISK_HIGH) if ch >= 240 else ("Borderline", RISK_MOD) if ch >= 200 else ("Desirable", RISK_LOW))))
    rows.append(("Fasting glucose", f"{gl:.0f} mg/dL",
                 *(("Diabetic", RISK_HIGH) if gl >= 126 else ("Pre-diabetic", RISK_MOD) if gl >= 100 else ("Normal", RISK_LOW))))
    pred = 220 - age
    pct = hr / pred * 100
    rows.append(("Max HR vs predicted", f"{hr:.0f} bpm · {pct:.0f}%",
                 *(("Blunted", RISK_MOD) if pct < 85 else ("Above max", RISK_MOD) if pct > 105 else ("Adequate", RISK_LOW))))
    rows.append(("Age", f"{age:.0f} yrs",
                 *(("Senior", RISK_MOD) if age >= 65 else ("Middle-aged", ACCENT) if age >= 40 else ("Young", RISK_LOW))))
    return rows


# =====================================================================================
# Header
# =====================================================================================
ui.header(
    "Aortica · Cardiovascular intelligence",
    "Cardiac risk, clearly explained",
    "Four complementary reasoning engines assess cardiac risk, explain their conclusions and recommend the most "
    "economical sequence of investigations to reach diagnostic certainty.",
    st.session_state["preset"],
    f"Age {vitals['age']:.0f} · BP {vitals['blood_pressure']:.0f} mmHg · Cholesterol {vitals['cholesterol']:.0f} mg/dL",
)

tabs = st.tabs([":material/monitor_heart: Overview", ":material/insights: Insights", ":material/psychology: Risk Reasoning",
                ":material/route: Diagnostic Plan", ":material/hub: Predictive Model", ":material/tune: Model Tuning",
                ":material/database: Cohort & Methods"])

# =====================================================================================
# TAB 1 · TRIAGE
# =====================================================================================
with tabs[0]:
    vs = vital_status()
    first_test = action.recommended_pathway[0].split(" (")[0] if action.recommended_pathway else "no further testing"
    spread = max(fr, mlp_prob, sugeno1) - min(fr, mlp_prob, sugeno1)
    headline = (
        f"A {vitals['age']:.0f}-year-old with {vs[0][2].lower()} blood pressure, {vs[1][2].lower()} cholesterol and "
        f"{vs[2][2].lower()} fasting glucose. Composite cardiac risk is <b>{composite:.1f}%</b>, which places the patient in "
        f"<b>Tier {tier_num}</b>. The strongest driver is <b>{top_driver.lower()}</b>, and the recommended first "
        f"investigation is <b>{first_test}</b>."
    )
    agree = "Engines agree closely" if spread < 15 else "Engines disagree: review the reasoning"
    ui.brief(headline, [(f"{lab} · {val} · {stat}", col) for lab, val, stat, col in vs],
             composite, f'<span class="mh-chip"><i style="background:{RISK_LOW if spread < 15 else RISK_MOD}"></i>'
             f'{agree} (spread {spread:.0f} pts)</span>')
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(ui.stat_card("Fuzzy logic assessment", f"{fr:.1f}%", f"{fuzzy_res['risk_category']} · Mamdani inference",
                             risk_color(fr), fr), unsafe_allow_html=True)
    c2.markdown(ui.stat_card("Neural network estimate", f"{mlp_prob:.1f}%", "Probability of heart disease",
                             risk_color(mlp_prob), mlp_prob), unsafe_allow_html=True)
    c3.markdown(ui.stat_card("Sugeno model estimate", f"{sugeno1:.1f}%", "First-order Takagi–Sugeno",
                             risk_color(sugeno1), sugeno1), unsafe_allow_html=True)
    c4.markdown(ui.stat_card("Decision utility", f"{action.expected_utility:.3f}", "Certainty vs cost and burden",
                             ACCENT, action.expected_utility * 100), unsafe_allow_html=True)

    g1, g2, g3 = st.columns([1.05, 1.1, 1.0])
    with g1:
        plot(charts.risk_gauge(composite, "Composite risk"))
    with g2:
        plot(charts.engine_consensus({"Mamdani FIS": fr, "MLP network": mlp_prob, "Sugeno TSK": sugeno1,
                                      "Composite": composite}))
    with g3:
        plot(charts.vitals_radar(vitals, height=290))

    tier_title = action.triage_tier.split(":", 1)[1].strip()
    ui.tier_banner(tier_num, f"Tier {tier_num} · {tier_title}",
                   f"Composite risk {composite:.1f}% ({risk_label(composite)}). The utility agent weighs certainty "
                   f"against cost, discomfort and residual risk; the A* planner needs {len(action.recommended_pathway)} "
                   f"investigation(s) to reach the target certainty.",
                   risk_color(composite))

    st.write("")
    r1, r2 = st.columns([1.25, 1])
    with r1:
        ui.html(ui.card('<div class="mh-eyebrow">Recommended care plan (simulated)</div>' + ui.bullet_list(action.prescriptive_advice)))
    with r2:
        ui.html(ui.card('<div class="mh-eyebrow">Vitals vs guideline bands</div>' + ui.vital_rows(vital_status())))

    ui.section("Recommended diagnostic pathway", "Least-cost sequence of investigations that reaches the target certainty (A* search)", "Diagnostic plan")
    steps = pathway_steps(action.recommended_pathway, composite / 100)
    ui.pathway(steps)
    tot_cost = sum(s["cost"] for s in steps)
    tot_disc = sum(s["discomfort"] for s in steps)
    final_h = steps[-1]["entropy"] if steps else binary_entropy(composite / 100)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pathway cost", f"${tot_cost:,.0f}")
    k2.metric("Cumulative discomfort", f"{tot_disc:.1f}")
    k3.metric("Residual entropy", f"{final_h:.3f} bits")
    k4.metric("Diagnostic certainty", f"{(1 - final_h) * 100:.1f}%")

    ui.section("Clinical reasoning", "Each guideline rule that applied to this patient and how strongly it fired", "Explainability")
    plot(charts.rule_strengths(fuzzy_res["rule_activations"]))

    ui.section("Measurement noise robustness",
               "Repeated noisy readings: fixed cut-offs flip categories, fuzzy reasoning changes gradually", "Reliability")
    n1, n2 = st.columns([1, 3])
    with n1:
        noise = st.slider("Sensor noise σ (mmHg / mg/dL)", 1.0, 12.0, 4.0, 0.5)
        trials = st.select_slider("Readings", [20, 40, 60, 100], value=40)
        sim = SoftVsHardComputingBenchmark.simulate_noise_robustness(vitals, noise_std=noise, trials=trials)
        flips = sum(1 for a, b in zip(sim["hard_categories"], sim["hard_categories"][1:]) if a != b)
        st.metric("Hard-logic category flips", f"{flips}", help="Consecutive readings that changed crisp category")
        st.metric("Fuzzy risk spread", f"±{sim['soft_risk_std']:.2f}%", help="Standard deviation of continuous fuzzy output")
    with n2:
        plot(charts.noise_experiment(sim))
        if sim["hard_instability_score"] > 1:
            st.caption(f"Fixed-threshold logic landed in **{sim['hard_instability_score']} different categories** for the same patient. "
                       f"Fuzzy output drifted smoothly around {sim['soft_risk_mean']:.1f}%.")
        else:
            st.caption("This patient sits far from every crisp cut-off, so both approaches stay stable. "
                       "Try the Borderline or Custom preset.")

    ui.section("Agent specification", "Performance, Environment, Actuators and Sensors (PEAS) of the diagnostic agent", "Design")
    peas = PEASSpecification()
    p1, p2, p3, p4 = st.columns(4)
    for col, title, items in [
        (p1, "Performance", [x.split(":")[0] for x in peas.performance_measures]),
        (p2, "Environment", [f"{k}: {v.split(' (')[0]}" for k, v in peas.environment_properties.items()]),
        (p3, "Actuators", [x.split(":")[0] for x in peas.actuators]),
        (p4, "Sensors", [x.split(":")[0] for x in peas.sensors]),
    ]:
        col.markdown(ui.card(f'<div class="mh-eyebrow">{title}</div>' + ui.bullet_list(items, numbered=False)), unsafe_allow_html=True)

    # ---- downloadable report
    rules_html = "".join(f"<tr><td>{r['rule']}</td><td>{r['strength']:.2f}</td><td>{r['rationale']}</td></tr>"
                         for r in fuzzy_res["rule_activations"])
    steps_html = "".join(f"<li>{s['name']} (${s['cost']:,.0f}, discomfort {s['discomfort']:.1f})</li>" for s in steps) or "<li>None required</li>"
    report = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Aortica report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:820px;margin:40px auto;color:#0f172a;line-height:1.5}}
h1{{color:#7A2333;margin-bottom:0;font-family:Georgia,serif}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border:1px solid #e2e8f0;padding:6px;text-align:left}}
.k{{display:inline-block;margin:6px 14px 6px 0;padding:10px 14px;border:1px solid #e2e8f0;border-radius:10px}}
.note{{background:#fef9c3;padding:10px;border-radius:8px;font-size:12px}}</style></head><body>
<h1>Aortica · Patient risk report</h1><p>Generated {datetime.now():%Y-%m-%d %H:%M}</p>
<h3>Inputs</h3><p>BP {vitals['blood_pressure']:.0f} mmHg · Cholesterol {vitals['cholesterol']:.0f} mg/dL · Glucose {vitals['glucose']:.0f} mg/dL ·
Max HR {vitals['heart_rate']:.0f} bpm · Age {vitals['age']:.0f}</p>
<h3>Results</h3><div class="k">Mamdani {fr:.1f}%</div><div class="k">MLP {mlp_prob:.1f}%</div><div class="k">Sugeno {sugeno1:.1f}%</div>
<div class="k"><b>Composite {composite:.1f}%</b></div><div class="k">Utility {action.expected_utility:.3f}</div>
<h3>{action.triage_tier}</h3><ul>{''.join(f'<li>{a}</li>' for a in action.prescriptive_advice)}</ul>
<h3>A* diagnostic pathway</h3><ol>{steps_html}</ol>
<h3>Fired fuzzy rules</h3><table><tr><th>Rule</th><th>α</th><th>Rationale</th></tr>{rules_html}</table>
<p class="note">Research prototype. Not a validated medical device; tiers, costs and recommendations are simulated.</p></body></html>"""
    st.write("")
    st.download_button("Download patient report", report, file_name="aortica_patient_report.html", mime="text/html", icon=":material/download:")

# =====================================================================================
# TAB 2 · INSIGHTS
# =====================================================================================
with tabs[1]:
    ui.section("What-if scenario planner", "Set treatment targets and see how much composite risk could fall", "Scenarios")
    w1, w2 = st.columns([1, 2.3])
    with w1:
        t_bp = st.slider("Target systolic BP (mmHg)", 90, 220, int(min(vitals["blood_pressure"], 125)), key="t_bp")
        t_chol = st.slider("Target cholesterol (mg/dL)", 120, 400, int(min(vitals["cholesterol"], 190)), key="t_chol")
        t_glu = st.slider("Target fasting glucose (mg/dL)", 60, 280, int(min(vitals["glucose"], 98)), key="t_glu")
        t_hr = st.slider("Target max heart rate (bpm)", 50, 220, int(vitals["heart_rate"]), key="t_hr")
    steps_wi, cur, running = [], composite, dict(vitals)
    for key, target, lab in [("blood_pressure", t_bp, "Lower BP"), ("cholesterol", t_chol, "Lower cholesterol"),
                             ("glucose", t_glu, "Control glucose"), ("heart_rate", t_hr, "Fitness (HR)")]:
        if float(target) != running[key]:
            running[key] = float(target)
            nxt = composite_for(running)
            steps_wi.append((lab, nxt - cur))
            cur = nxt
    projected = cur
    with w2:
        plot(charts.whatif_waterfall(composite, steps_wi, projected))
    with w1:
        delta = projected - composite
        ui.html(ui.card(ui.kpis([("Now", f"{composite:.0f}%", risk_color(composite)),
                                 ("Projected", f"{projected:.0f}%", risk_color(projected)),
                                 ("Change", f"{delta:+.0f}", RISK_LOW if delta <= 0 else RISK_CRIT)]), padding="14px"))
        new_tier = 1 if projected < 25 else 2 if projected < 55 else 3 if projected < 80 else 4
        st.caption(f"Projected tier: **Tier {new_tier}** (currently Tier {tier_num}). Interventions are applied in order, "
                   "so each bar shows the extra benefit of that step. Age is held constant.")

    ui.section("Risk drivers", "Which vital moves this patient's risk most", "Sensitivity")
    d1, d2 = st.columns([2.3, 1])
    with d1:
        plot(charts.sensitivity_tornado(sensitivity, composite))
    with d2:
        ranked = sorted(sensitivity, key=lambda r: abs(r[2] - r[1]), reverse=True)
        rows = "".join(f'<div class="mh-row"><span class="l">{i+1}. {n}</span><span class="v">±{abs(h-l)/2:.1f} pts</span></div>'
                       for i, (n, l, h) in enumerate(ranked))
        ui.html(ui.card('<div class="mh-eyebrow">Impact ranking</div>' + rows))

    ui.section("Patients like this one", "The 20 most similar patients in the cohort and what happened to them", "Similarity")
    feats = ["age", "trestbps", "chol", "thalach", "fbs"]
    X = heart_df[feats].values.astype(float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    q = np.array([vitals["age"], vitals["blood_pressure"], vitals["cholesterol"], vitals["heart_rate"],
                  1.0 if vitals["glucose"] > 120 else 0.0])
    dist = np.sqrt((((X - mu) / sd - (q - mu) / sd) ** 2).sum(1))
    nn = heart_df.iloc[np.argsort(dist)[:20]].copy()
    nn.insert(0, "similarity", np.round(100 * np.exp(-np.sort(dist)[:20] / 2), 0))
    pos_nn = int(nn["target"].sum())
    s1, s2 = st.columns([1, 2.3])
    with s1:
        plot(charts.outcome_donut(pos_nn, len(nn) - pos_nn))
    with s2:
        st.dataframe(nn[["similarity", "age", "sex", "cp", "trestbps", "chol", "thalach", "fbs", "target"]],
                     width="stretch", hide_index=True, height=300,
                     column_config={"similarity": st.column_config.ProgressColumn("Similarity", format="%d%%", min_value=0, max_value=100),
                                    "target": st.column_config.CheckboxColumn("Disease"),
                                    "trestbps": "BP", "chol": "Chol", "thalach": "HR max"})
        st.caption("Nearest neighbours by standardised Euclidean distance on age, BP, cholesterol, max heart rate and fasting glucose.")

    ui.section("Patient register", "Save patients during a session and compare them side by side", "Compare")
    if "register" not in st.session_state:
        st.session_state.register = []
    r1, r2, r3 = st.columns([2, 1, 1])
    with r1:
        pname = st.text_input("Patient label", value=f"{st.session_state['preset']} #{len(st.session_state.register) + 1}",
                              label_visibility="collapsed")
    with r2:
        if st.button("Save current patient", icon=":material/bookmark_add:", width="stretch"):
            st.session_state.register.append({
                "Patient": pname, "Age": int(vitals["age"]), "BP": int(vitals["blood_pressure"]),
                "Chol": int(vitals["cholesterol"]), "Glucose": int(vitals["glucose"]), "HR max": int(vitals["heart_rate"]),
                "Fuzzy": round(fr, 1), "Neural net": round(mlp_prob, 1), "Composite": round(composite, 1), "Tier": tier_num})
            st.toast(f"Saved {pname} to the register")
    with r3:
        if st.button("Clear register", icon=":material/delete_sweep:", width="stretch"):
            st.session_state.register = []
    if st.session_state.register:
        reg = pd.DataFrame(st.session_state.register)
        plot(charts.register_compare(reg))
        st.dataframe(reg, width="stretch", hide_index=True,
                     column_config={"Composite": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})
        st.download_button("Download register (CSV)", reg.to_csv(index=False), "aortica_patient_register.csv", "text/csv")
    else:
        ui.empty_state("No patients saved yet. Load a case or adjust the sliders, then press <b>Save current patient</b>.")

# =====================================================================================
# TAB 3 · FUZZY LAB
# =====================================================================================
with tabs[2]:
    ui.section("Fuzzification", "All five linguistic input variables with the patient's crisp value", "01")
    plot(charts.membership_grid(fis, vitals))

    f1, f2 = st.columns([1, 2.4])
    with f1:
        var_choice = st.radio("Inspect variable", ["blood_pressure", "cholesterol", "glucose", "heart_rate", "age"],
                              format_func=lambda v: charts.VAR_LABELS[v][0])
        degrees = fuzzified[var_choice]
        rows = "".join(f'<div class="mh-row"><span class="l">{t}</span><span class="v">μ = {m:.3f}</span></div>'
                       for t, m in degrees.items())
        ui.html(ui.card('<div class="mh-eyebrow">Membership degrees</div>' + rows))
        mf_types = ", ".join(sorted({type(mf).__name__.replace("MF", "") for mf in fis.inputs[var_choice].terms.values()}))
        st.caption(f"Shapes used: {mf_types}")
    with f2:
        plot(charts.membership_figure(fis.inputs[var_choice], vitals[var_choice]))

    ui.section("Inference & defuzzification", "Clip each consequent at α, aggregate with max, then collapse to a crisp score", "02")
    all_methods = {m: fis.compute(vitals, defuzz_method=m) for m in ("centroid", "mom", "bisector")}
    d1, d2 = st.columns([2.4, 1])
    with d1:
        plot(charts.aggregation_figure(fis, all_methods))
    with d2:
        for m, lab in [("centroid", "Centroid (COG)"), ("mom", "Mean of maxima"), ("bisector", "Bisector")]:
            st.metric(lab, f"{all_methods[m]['risk_score']:.1f}%", all_methods[m]["risk_category"], delta_color="off")
    with st.expander("Defuzzification formulas"):
        st.latex(r"z^*_{COG}=\frac{\sum_i z_i\,\mu_{agg}(z_i)}{\sum_i \mu_{agg}(z_i)}\qquad "
                 r"z^*_{MOM}=\frac{1}{|M|}\sum_{z_i\in M} z_i\qquad \int_{z_{min}}^{z^*}\mu\,dz=\int_{z^*}^{z_{max}}\mu\,dz")
        st.latex(r"\mu_{clip}(z)=\min(\alpha_r,\mu_{C_r}(z))\qquad \mu_{agg}(z)=\max_r \mu_{clip,r}(z)")

    ui.section("Control surface", "How risk responds to BP and cholesterol with the other inputs held at the patient's values", "03")
    bps, chols, zgrid = risk_surface_grid(vitals["glucose"], vitals["heart_rate"], vitals["age"])
    plot(charts.risk_surface(bps, chols, zgrid, vitals["blood_pressure"], vitals["cholesterol"], fr))

    ui.section("Mamdani vs Sugeno and the ANFIS architecture", "Fuzzy-set consequents vs functional consequents", "04")
    s1, s2 = st.columns([1, 1.5])
    with s1:
        plot(charts.mamdani_vs_sugeno(fr, sugeno0, sugeno1, height=330))
    with s2:
        plot(charts.anfis_diagram())
        st.caption("Architecture view only: the five ANFIS layers are illustrated, not trained end-to-end.")
    st.latex(r"z^*_{TSK}=\frac{\sum_i w_i z_i}{\sum_i w_i},\qquad z_i=p_0+p_1\,BP+p_2\,Chol+p_3\,Age")
    anfis = SugenoFIS.anfis_architecture_breakdown()
    st.dataframe(pd.DataFrame(list(anfis.items()), columns=["Layer", "Function"]), width="stretch", hide_index=True)

    with st.expander(f"Full rule base · {len(fis.rules)} AHA-guided rules"):
        st.dataframe(pd.DataFrame([{"#": i + 1, "Rule": str(r), "Operator": r.operator, "Consequent": r.consequent_term,
                                    "Rationale": r.clinical_rationale} for i, r in enumerate(fis.rules)]),
                     width="stretch", hide_index=True)

# =====================================================================================
# TAB 3 · PATHWAY SEARCH
# =====================================================================================
with tabs[3]:
    ui.section("Configure the search problem", "States = sets of tests performed; goal = entropy ≤ τ within budget", "01")
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        tau = st.slider("Target entropy τ (bits)", 0.05, 0.40, 0.20, 0.01)
    with q2:
        prior = st.slider("Prior disease probability", 0.05, 0.95, float(np.clip(round(composite / 100, 2), 0.05, 0.95)), 0.01,
                          help="Defaults to the patient's composite risk")
    with q3:
        budget = st.slider("Budget ($)", 100, 4000, 2500, 50)
    with q4:
        lam = st.slider("Discomfort weight λ", 0.0, 60.0, 12.0, 1.0, help="Step cost = $ + λ · discomfort")

    engine = ClinicalPathwaySearch(discomfort_weight=lam, max_budget_dollars=float(budget))
    results = engine.compare_search_algorithms(target_entropy=tau, prior=prior)
    h0 = binary_entropy(prior)

    ui.section("Algorithm comparison", f"Initial entropy H(p) = {h0:.3f} bits", "02")
    cols = st.columns(3)
    best_cost = min(r["total_dollar_cost"] + lam * r["total_discomfort"] for r in results if r["final_entropy"] <= tau) \
        if any(r["final_entropy"] <= tau for r in results) else None
    for col, r, color in zip(cols, results, [PRIMARY, ACCENT, VIOLET]):
        reached = r["final_entropy"] <= tau
        comp = r["total_dollar_cost"] + lam * r["total_discomfort"]
        badge = '<span class="mh-badge">LOWEST COST</span>' if reached and best_cost is not None and abs(comp - best_cost) < 1e-6 else ""
        status = (f'<span style="color:{RISK_LOW}">✓ goal reached</span>' if reached
                  else f'<span style="color:{RISK_CRIT}">✗ goal not reached</span>')
        col.markdown(ui.card(
            f'<div class="mh-eyebrow" style="color:{color}">{r["algorithm"]} {badge}</div>'
            f'<div class="mh-big" style="color:{color};font-size:1.9rem">${r["total_dollar_cost"]:,.0f}</div>'
            f'<div class="mh-sub">{status}</div>'
            + ui.kv_table({"Composite cost g": f"{comp:,.0f}", "Discomfort": f"{r['total_discomfort']:.1f}",
                           "Certainty": f"{r['certainty_percentage']:.1f}%", "Nodes expanded": f"{r['nodes_expanded']}",
                           "Tests": f"{len(r['path'])}"})), unsafe_allow_html=True)
    st.write("")
    plot(charts.search_comparison(results))

    astar = results[0]
    ui.section("A* optimal pathway", "Shown in clinical escalation order (least invasive first)", "03")
    a_steps = []
    hh = h0
    for name in astar["path"]:
        t = engine.test_catalog[name]
        hh *= (1 - t.entropy_reduction)
        a_steps.append(dict(name=name, cost=t.cost_dollars, discomfort=t.discomfort_score, entropy=hh))
    ui.pathway(a_steps)
    w1, w2 = st.columns(2)
    with w1:
        plot(charts.entropy_waterfall(a_steps, h0, tau))
    with w2:
        plot(charts.astar_trace(astar["search_trace"], tau))

    with st.expander("A* search trace table"):
        tr = pd.DataFrame(astar["search_trace"])
        tr["tests"] = tr["tests"].apply(lambda t: " + ".join(x.split(" (")[0] for x in t) or "∅ (start)")
        st.dataframe(tr, width="stretch", hide_index=True, height=320)

    ui.section("Heuristic and admissibility", "", "04")
    m1, m2 = st.columns([1.3, 1])
    with m1:
        st.latex(r"f(n)=g(n)+h(n),\qquad h(n)=\frac{\max(0,\,H(n)-\tau)}{\varepsilon_{max}},\qquad "
                 r"\varepsilon_{max}=\max_t\frac{\Delta H_t}{c(t)}")
        st.markdown(
            "Each test multiplies entropy by (1 − r), so the bits it removes are H·r ≤ r. No test can buy more than "
            "ε<sub>max</sub> bits per unit cost, which means h(n) never overestimates the true remaining cost. "
            "A* is therefore optimal over this state space, while Greedy (f = h) and Hill Climbing (local entropy descent) are not.",
            unsafe_allow_html=True)
    with m2:
        eff = pd.DataFrame([{"Test": t.name.split(" (")[0], "ΔH / cost ×1000": t.entropy_reduction / t.total_step_cost(lam) * 1000}
                            for t in engine.test_catalog.values()]).sort_values("ΔH / cost ×1000", ascending=False)
        st.dataframe(eff, width="stretch", hide_index=True,
                     column_config={"ΔH / cost ×1000": st.column_config.ProgressColumn(format="%.3f", min_value=0,
                                                                                    max_value=float(eff.iloc[:, 1].max()))})

# =====================================================================================
# TAB 4 · NEURAL NETWORK
# =====================================================================================
with tabs[4]:
    ui.section("Live forward pass", "Node colour = activation magnitude for the current patient · edges = strongest weights "
               "(blue positive, orange negative)", "01")
    z1, a1, z2, a2, yhat = mlp_model.forward(mlp_model.transform(ann_x))
    raw_inputs = mlp_model.transform(ann_x)
    n1, n2 = st.columns([2.2, 1])
    with n1:
        plot(charts.network_diagram(mlp_model, [raw_inputs, a1, a2, yhat], ["Age", "BP", "Chol", "FBS>120", "HRmax"]))
    with n2:
        ui.html(ui.card('<div class="mh-eyebrow">Architecture</div>' + ui.kv_table({
            "Topology": "5 → 16 → 8 → 1", "Hidden activation": "ReLU", "Output": "Sigmoid",
            "Loss": "Binary cross-entropy + L2", "Optimiser": "Momentum SGD (β = 0.9)", "Init": "He normal",
            "Batch size": "24", "Epochs": f"{len(mlp_model.training_history)}",
            "Train / test": f"{eval_metrics['train_size']} / {eval_metrics['test_size']}",
            "Active H1 neurons": f"{int((a1 > 0).sum())} / {mlp_model.h1_dim}",
        })))

    ui.section("Test-set evaluation", "Hold-out 25 % of the Cleveland cohort", "02")
    e = eval_metrics
    cols = st.columns(6)
    for col, (lab, val) in zip(cols, [("Accuracy", f"{e['accuracy']*100:.1f}%"), ("Precision", f"{e['precision']*100:.1f}%"),
                                      ("Recall", f"{e['recall']*100:.1f}%"), ("Specificity", f"{e['specificity']*100:.1f}%"),
                                      ("F1", f"{e['f1_score']:.3f}"), ("ROC-AUC", f"{e['roc_auc']:.3f}")]):
        col.metric(lab, val)
    v1, v2, v3 = st.columns(3)
    with v1:
        plot(charts.confusion_matrix(e["confusion_matrix"]))
    with v2:
        plot(charts.roc_curve(e["roc_curve"], e["roc_auc"]))
    with v3:
        plot(charts.training_curves(mlp_model.training_history))
    st.caption(f"Clinically, recall matters most: each false negative (FN = {e['confusion_matrix']['FN']}) is a diseased patient "
               f"the model would miss. Precision guards against unnecessary invasive follow-up "
               f"(FP = {e['confusion_matrix']['FP']}).")

    ui.section("Backpropagation equations", "Generalised delta rule implemented in pure NumPy", "03")
    b1, b2 = st.columns(2)
    with b1:
        st.latex(r"Z^{[1]}=XW^{[1]}+b^{[1]},\;A^{[1]}=\text{ReLU}(Z^{[1]})")
        st.latex(r"Z^{[2]}=A^{[1]}W^{[2]}+b^{[2]},\;A^{[2]}=\text{ReLU}(Z^{[2]})")
        st.latex(r"\hat y=\sigma(A^{[2]}W^{[3]}+b^{[3]})")
    with b2:
        st.latex(r"\delta^{[3]}=\hat y-y,\quad \delta^{[l]}=\big(\delta^{[l+1]}W^{[l+1]\top}\big)\odot\text{ReLU}'(Z^{[l]})")
        st.latex(r"v\leftarrow\beta v+(1-\beta)\nabla_W\mathcal{L},\quad W\leftarrow W-\eta v")
        st.latex(r"\mathcal{L}=-\tfrac1N\sum[y\log\hat y+(1-y)\log(1-\hat y)]+\tfrac{\lambda}{2N}\sum\|W\|^2")

# =====================================================================================
# TAB 5 · OPTIMIZATION LAB
# =====================================================================================
with tabs[5]:
    ga_tab, pso_tab = st.tabs(["Genetic algorithm · biomarker selection", "Particle swarm · fuzzy tuning"])

    with ga_tab:
        o1, o2 = st.columns([1, 2.6])
        with o1:
            ui.section("Settings", "", "Genetic algorithm")
            ga_pop = st.slider("Population", 10, 40, 20, 2)
            ga_gen = st.slider("Generations", 5, 40, 15)
            ga_pm = st.slider("Mutation rate pₘ", 0.01, 0.25, 0.06, 0.01)
            ga_pc = st.slider("Crossover rate p꜀", 0.5, 1.0, 0.85, 0.05)
            ga_gamma = st.slider("Parsimony penalty γ", 0.0, 0.25, 0.08, 0.01)
            ga_sel = st.radio("Selection", ["tournament", "roulette"], horizontal=True)
            if st.button("Run genetic algorithm", width="stretch"):
                feats = [c for c in heart_df.columns if c != "target"]
                ga = GeneticFeatureSelector(population_size=ga_pop, generations=ga_gen, mutation_rate=ga_pm,
                                            crossover_rate=ga_pc, parsimony_penalty=ga_gamma, selection_method=ga_sel)
                with st.spinner("Evolving chromosomes…"):
                    out = ga.fit(heart_df[feats].values, heart_df["target"].values, feats)
                st.session_state["ga_out"] = (out, feats)
        with o2:
            if "ga_out" in st.session_state:
                out, feats = st.session_state["ga_out"]
                g1, g2, g3 = st.columns(3)
                g1.metric("Best fitness", f"{out['best_fitness']:.4f}")
                g2.metric("3-fold CV accuracy", f"{out['best_cv_accuracy']*100:.1f}%")
                g3.metric("Biomarkers kept", f"{out['selected_count']} / {len(feats)}")
                plot(charts.chromosome_strip(out["best_chromosome"], feats))
                plot(charts.ga_convergence(out["history"]))
            else:
                ui.empty_state('Set the hyperparameters and press <b>Run genetic algorithm</b> to watch the population converge.')
        st.latex(r"\text{Fitness}(C)=\text{CV-Acc}(C)-\gamma\frac{|C|}{M}\qquad "
                 r"m(H,t+1)\ge m(H,t)\frac{f(H)}{\bar f}\Big[1-p_c\frac{\delta(H)}{L-1}-o(H)p_m\Big]")
        st.caption("Fitness model: StandardScaler + logistic regression, 3-fold cross-validation. Elitism keeps the top 2 chromosomes.")

    with pso_tab:
        o1, o2 = st.columns([1, 2.6])
        with o1:
            ui.section("Settings", "", "Particle swarm")
            ps_n = st.slider("Particles", 6, 30, 12, 2)
            ps_it = st.slider("Iterations", 5, 30, 12)
            ps_c1 = st.slider("Cognitive c₁", 0.5, 2.5, 1.8, 0.1)
            ps_c2 = st.slider("Social c₂", 0.5, 2.5, 1.8, 0.1)
            ps_s = st.slider("Patients in objective", 20, 120, 40, 10)
            if st.button("Run particle swarm", width="stretch"):
                tuner = ParticleSwarmTuner(num_particles=ps_n, max_iterations=ps_it, c1=ps_c1, c2=ps_c2)
                with st.spinner("Particles exploring membership boundaries…"):
                    out = tuner.fit(heart_df, sample_size=ps_s)
                tuned_fis = MamdaniFIS()
                tuner._apply_params_to_fis(tuned_fis, np.array(list(out["tuned_parameters"].values())))
                st.session_state["pso_out"] = (out, tuned_fis)
        with o2:
            if "pso_out" in st.session_state:
                out, tuned_fis = st.session_state["pso_out"]
                p1, p2, p3 = st.columns(3)
                p1.metric("Baseline RMSE", f"{out['baseline_rmse']:.2f}")
                p2.metric("Tuned RMSE", f"{out['tuned_rmse']:.2f}", f"-{out['improvement_pct']:.1f}%", delta_color="inverse")
                tuned_risk = tuned_fis.compute(vitals)["risk_score"]
                p3.metric("This patient, tuned FIS", f"{tuned_risk:.1f}%", f"{tuned_risk - fr:+.1f} vs default", delta_color="off")
                plot(charts.pso_convergence(out["convergence_curve"], out["baseline_rmse"]))
                t1, t2 = st.columns(2)
                with t1:
                    plot(charts.mf_overlay(fis.inputs["blood_pressure"], tuned_fis.inputs["blood_pressure"]))
                with t2:
                    plot(charts.mf_overlay(fis.inputs["cholesterol"], tuned_fis.inputs["cholesterol"]))
                st.dataframe(pd.DataFrame([{"Parameter": k.replace("_", " "), "Tuned value": round(v, 2)}
                                           for k, v in out["tuned_parameters"].items()]), width="stretch", hide_index=True)
            else:
                ui.empty_state('Press <b>Run particle swarm</b> to tune six BP and cholesterol membership boundaries against cohort outcomes.')
        st.latex(r"v_i^{t+1}=w(t)\,v_i^t+c_1r_1(p_i-x_i^t)+c_2r_2(g-x_i^t),\qquad x_i^{t+1}=x_i^t+v_i^{t+1}")
        st.caption("Objective: RMSE between fuzzy risk and simulated targets (85 % if diseased, 20 % if healthy). "
                   "This demonstrates optimisation, not clinical calibration.")

# =====================================================================================
# TAB 6 · DATA & DOCS
# =====================================================================================
with tabs[6]:
    data_tab, guide_tab, arch_tab = st.tabs(["Cohort explorer", "Clinical knowledge base", "Architecture"])

    with data_tab:
        pos = int((heart_df["target"] == 1).sum())
        neg = len(heart_df) - pos
        d1, d2, d3, d4 = st.columns(4)
        d1.markdown(ui.stat_card("Patients", f"{len(heart_df)}", "UCI Cleveland cohort", PRIMARY), unsafe_allow_html=True)
        d2.markdown(ui.stat_card("Attributes", f"{heart_df.shape[1] - 1}", "+ binary target", ACCENT), unsafe_allow_html=True)
        d3.markdown(ui.stat_card("Disease present", f"{pos}", f"{pos/len(heart_df)*100:.1f}% of cohort", RISK_CRIT,
                                 pos / len(heart_df) * 100), unsafe_allow_html=True)
        d4.markdown(ui.stat_card("Healthy", f"{neg}", f"{neg/len(heart_df)*100:.1f}% of cohort", RISK_LOW,
                                 neg / len(heart_df) * 100), unsafe_allow_html=True)

        ui.section("Filter the cohort", "", "01")
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            status = st.segmented_control("Diagnosis", ["All", "Disease", "Healthy"], default="All")
        with fc2:
            amin, amax = int(heart_df.age.min()), int(heart_df.age.max())
            age_rng = st.slider("Age range", amin, amax, (amin, amax))
        with fc3:
            cp_names = {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal", 3: "Asymptomatic"}
            cps = st.multiselect("Chest pain type", [0, 1, 2, 3], default=[0, 1, 2, 3], format_func=cp_names.get)
        fdf = heart_df[(heart_df.age >= age_rng[0]) & (heart_df.age <= age_rng[1])]
        if status == "Disease":
            fdf = fdf[fdf.target == 1]
        elif status == "Healthy":
            fdf = fdf[fdf.target == 0]
        if cps:
            fdf = fdf[fdf.cp.isin(cps)]
        st.caption(f"{len(fdf)} of {len(heart_df)} records match")
        st.dataframe(fdf, width="stretch", height=260, hide_index=True,
                     column_config={"target": st.column_config.CheckboxColumn("disease"),
                                    "chol": st.column_config.ProgressColumn("chol", format="%d", min_value=100, max_value=570),
                                    "thalach": st.column_config.ProgressColumn("thalach", format="%d", min_value=60, max_value=210)})

        ui.section("Distributions", "The star marks the patient from the sidebar", "02")
        x1, x2 = st.columns(2)
        with x1:
            plot(charts.cohort_scatter(fdf if len(fdf) else heart_df, vitals))
        with x2:
            feat = st.selectbox("Feature", ["age", "thalach", "oldpeak", "trestbps", "chol"],
                                format_func=lambda c: {"age": "Age", "thalach": "Max heart rate", "oldpeak": "ST depression",
                                                       "trestbps": "Resting BP", "chol": "Cholesterol"}[c])
            plot(charts.feature_distribution(heart_df, feat, feat), key="dist")
        plot(charts.correlation_heatmap(heart_df))
        with st.expander("Descriptive statistics"):
            st.dataframe(heart_df.describe().T.round(2), width="stretch")
        st.download_button("Download filtered cohort (CSV)", fdf.to_csv(index=False), "cohort_filtered.csv", "text/csv")

    with guide_tab:
        ui.section("Guideline cut-offs behind the fuzzy sets", "", "Guidelines")
        st.dataframe(pd.DataFrame([
            {"Parameter": "Systolic BP", "Normal": "< 120 mmHg", "Borderline": "120–139 mmHg", "High": "≥ 140 (crisis ≥ 180)", "Source": "AHA/ACC 2017"},
            {"Parameter": "Total cholesterol", "Normal": "< 200 mg/dL", "Borderline": "200–239 mg/dL", "High": "≥ 240 mg/dL", "Source": "NCEP ATP III"},
            {"Parameter": "Fasting glucose", "Normal": "< 100 mg/dL", "Borderline": "100–125 mg/dL", "High": "≥ 126 mg/dL", "Source": "ADA"},
            {"Parameter": "Max heart rate", "Normal": "≈ 220 − age", "Borderline": "Blunted response", "High": "Marked tachy/bradycardia", "Source": "Framingham"},
        ]), width="stretch", hide_index=True)
        ui.section("Simulated diagnostic test catalog", "Costs and information gains are illustrative, not real hospital data", "Diagnostics")
        st.dataframe(pd.DataFrame([{"Test": t.name, "Cost ($)": t.cost_dollars, "Discomfort": t.discomfort_score,
                                    "Entropy reduction": t.entropy_reduction, "Purpose": t.description}
                                   for t in catalog.values()]), width="stretch", hide_index=True,
                     column_config={"Entropy reduction": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                                    "Discomfort": st.column_config.ProgressColumn(format="%.1f", min_value=0, max_value=10)})
        ui.section("Triage tiers", "Composite-risk thresholds used by the utility agent", "Triage")
        t_cols = st.columns(4)
        for col, (n, rng, name, c) in zip(t_cols, [(1, "< 25 %", "Routine maintenance", RISK_LOW),
                                                   (2, "25–55 %", "Preventive cardiology", RISK_MOD),
                                                   (3, "55–80 %", "Urgent specialist referral", RISK_HIGH),
                                                   (4, "≥ 80 %", "Critical intervention", RISK_CRIT)]):
            col.markdown(ui.stat_card(f"Tier {n}", rng, name, c), unsafe_allow_html=True)
        st.latex(r"U(a)=w_1\,\text{Certainty}+w_2(1-\tfrac{\text{Cost}}{2500})+w_3(1-\tfrac{\text{Discomfort}}{20})"
                 r"+w_4(1-\tfrac{\text{Risk}}{100}),\quad w=(0.45,0.20,0.15,0.20)")

    with arch_tab:
        ui.section("System pipeline", "", "Architecture")
        flow = [("Patient vitals", "BP · chol · glucose · HR · age", MUTED),
                ("PEAS agent", "perceives + normalises inputs", VIOLET),
                ("Mamdani FIS", "16 rules · centroid", PRIMARY),
                ("MLP classifier", "5-16-8-1 · backprop", ACCENT),
                ("Utility agent", "0.6 FIS + 0.4 MLP · EU(a)", RISK_MOD),
                ("A* planner", "entropy-driven test order", RISK_HIGH),
                ("Triage + report", "tier · plan · pathway", RISK_CRIT)]
        ui.html('<div class="mh-path">' + '<div class="mh-arrow">→</div>'.join(
            f'<div class="mh-step" style="border-color:{c}55"><div class="k" style="color:{c}">{i+1:02d}</div>'
            f'<div class="t">{a}</div><div class="m">{b}</div></div>' for i, (a, b, c) in enumerate(flow)) + "</div>")
        st.write("")
        st.dataframe(pd.DataFrame([
            {"Module": "src/agents/diagnostic_agent.py", "Concepts": "PEAS, goal-based & utility-based agents, soft vs hard computing"},
            {"Module": "src/fuzzy/membership.py", "Concepts": "Triangular, trapezoidal, Gaussian membership functions"},
            {"Module": "src/fuzzy/mamdani_fis.py", "Concepts": "Linguistic variables, 16-rule Mamdani FIS, centroid / MOM / bisector"},
            {"Module": "src/fuzzy/sugeno_fis.py", "Concepts": "Zero- and first-order TSK, ANFIS layer breakdown"},
            {"Module": "src/models/mlp_classifier.py", "Concepts": "NumPy MLP, backprop, momentum SGD, L2, ROC"},
            {"Module": "src/search/astar_pathway.py", "Concepts": "A*, Greedy best-first, steepest-ascent hill climbing"},
            {"Module": "src/optimization/genetic_selector.py", "Concepts": "Binary GA, tournament / roulette, crossover, mutation, elitism"},
            {"Module": "src/optimization/pso_tuner.py", "Concepts": "PSO with decaying inertia tuning fuzzy MF boundaries"},
        ]), width="stretch", hide_index=True)
        ui.disclaimer()

ui.html('<div class="mh-foot">Aortica v2.0 · Cardiovascular intelligence · Research prototype, not for clinical use</div>')
