<p align="center">
  <img src="docs/banner.png" alt="Aortica: cardiac risk, clearly explained" width="100%">
</p>

<p align="center">
    <a href="https://aortica-heart.streamlit.app/"><img alt="Live demo"             src="https://img.shields.io/badge/Live%20demo-Open%20app-7A2333?style=flat-square&logo=streamlit&logoColor=white"> </a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-14213D?style=flat-square&logo=python&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.50%2B-7A2333?style=flat-square&logo=streamlit&logoColor=white">
  <img alt="Plotly" src="https://img.shields.io/badge/Plotly-interactive-1F4E79?style=flat-square&logo=plotly&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-from%20scratch-B08D57?style=flat-square&logo=numpy&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-20%20passing-3E7C59?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-5E6577?style=flat-square">
</p>

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#demo">Demo</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#project-structure">Structure</a>
</p>

---

**Aortica** is an explainable decision-support system for cardiovascular risk. Enter five vitals and it scores cardiac risk with four reasoning engines, explains in plain language why it reached that score, projects how treatment would change it, and plans the cheapest sequence of tests that reaches a confident diagnosis.

All of the intelligence is written from first principles: the fuzzy inference engines, the neural network, the search algorithms, the genetic algorithm and particle swarm optimisation. None of it is a black-box library call.

> [!IMPORTANT]
> Aortica is a research prototype, **not a medical device**. Risk tiers, test costs and recommendations are simulated parameters, not clinical advice.

## Highlights

<table>
<tr>
<td width="50%" valign="top">

**Live clinical brief**<br>
A plain-language summary of the patient, a risk spectrum and status chips for each vital. It updates as you move the sliders.

**Four reasoning engines**<br>
Mamdani fuzzy inference (16 guideline rules), Sugeno TSK, a NumPy neural network (5 → 16 → 8 → 1) and a blended composite score.

**Explainability built in**<br>
Every fired rule with its strength and clinical rationale, a 3D fuzzy control surface, and three defuzzification methods side by side.

**Diagnostic planning**<br>
A\* search finds the lowest-cost route to diagnostic certainty. It is benchmarked against Greedy best-first search and hill climbing, with a proof that its heuristic is admissible.

</td>
<td width="50%" valign="top">

**What-if scenario planner**<br>
Set treatment targets and a waterfall chart shows how much each intervention lowers risk.

**Risk drivers**<br>
A sensitivity chart ranks which vital moves this patient's risk the most.

**Patients like this one**<br>
The 20 most similar patients in the cohort, and how many of them had heart disease.

**Model tuning**<br>
A genetic algorithm selects biomarkers, and particle swarm optimisation tunes the fuzzy membership boundaries. Both show live convergence charts.

**Exports**<br>
An HTML patient report, a session patient register and filtered cohort data as CSV.

</td>
</tr>
</table>

▶️Demo

<p align="center">
  <img src="docs/demo.gif" alt="Aortica demo" width="100%">
</p>

## Gallery

| | |
|:---:|:---:|
| <img src="docs/screenshots/overview.png" alt="Overview"> | <img src="docs/screenshots/insights.png" alt="Insights"> |
| **Overview**: clinical brief, engine scores, triage tier | **Insights**: what-if planner, risk drivers, similar patients |
| <img src="docs/screenshots/risk_reasoning.png" alt="Risk reasoning"> | <img src="docs/screenshots/diagnostic_plan.png" alt="Diagnostic plan"> |
| **Risk reasoning**: fuzzification, inference, control surface | **Diagnostic plan**: A\* vs Greedy vs hill climbing |
| <img src="docs/screenshots/predictive_model.png" alt="Predictive model"> | <img src="docs/screenshots/model_tuning.png" alt="Model tuning"> |
| **Predictive model**: live forward pass, ROC, training curves | **Model tuning**: genetic algorithm and particle swarm |

## Quick start
Try it online at **[aortica-heart.streamlit.app](https://aortica-heart.streamlit.app/)**, or run it locally:
```bash
git clone https://github.com/tanmay-madan/aortica.git
cd aortica
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

The app opens at **http://localhost:8501**. Run the tests with:

```bash
python -m unittest discover -s tests -v
```

Everything runs locally: no API keys, no cloud services, no database.

## How it works

```mermaid
flowchart LR
    V([Patient vitals]) --> F[Mamdani fuzzy<br/>inference]
    V --> N[Neural network<br/>5-16-8-1]
    V --> S[Sugeno TSK]
    F --> U{{Utility-based<br/>agent}}
    N --> U
    U --> T[Triage tier<br/>+ care plan]
    U --> A[A* diagnostic<br/>planner]
    T --> R([Clinical brief<br/>+ report])
    A --> R
    G[Genetic algorithm] -. feature selection .-> N
    P[Particle swarm] -. tunes membership .-> F
```

| Component | What it does | Key idea |
|---|---|---|
| Fuzzy inference | Turns vitals into a graded risk score | min T-norm, max aggregation, centroid z* = Σ zμ(z) / Σ μ(z) |
| Neural network | Estimates the probability of disease | ReLU hidden layers, sigmoid output, momentum SGD, L2 |
| Utility agent | Picks the triage tier | U = 0.45·certainty + 0.20·(1 − cost) + 0.15·(1 − discomfort) + 0.20·(1 − risk) |
| A\* planner | Orders the investigations | f(n) = g(n) + h(n), with an admissible entropy heuristic |
| Genetic algorithm | Finds compact biomarker panels | fitness = CV accuracy − γ · (features used / total) |
| Particle swarm | Tunes fuzzy set boundaries | v ← w·v + c₁r₁(pBest − x) + c₂r₂(gBest − x) |

## Results

Neural network on a 25% hold-out of the UCI Cleveland Heart Disease dataset (303 patients, seed 42):

| Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 72.4% | 68.8% | **84.6%** | 59.5% | 0.759 | 0.793 |

Recall is the priority in cardiac screening, because a missed diagnosis costs more than a false alarm. The genetic algorithm finds an 8-biomarker panel that reaches **86.5%** cross-validated accuracy.

## Project structure

```text
aortica/
├── app/
│   ├── app.py                 # Streamlit application (7 tabs)
│   └── ui/
│       ├── theme.py           # design tokens, CSS, chart template
│       ├── components.py      # brief, cards, pathway, header
│       └── charts.py          # every Plotly figure
├── src/
│   ├── agents/                # PEAS, goal- & utility-based agents
│   ├── fuzzy/                 # membership functions, Mamdani, Sugeno
│   ├── models/                # NumPy neural network + backprop
│   ├── search/                # A*, Greedy best-first, hill climbing
│   └── optimization/          # genetic algorithm, particle swarm
├── data/heart.csv             # UCI Cleveland Heart Disease dataset
├── tests/test_cdss.py         # 20 unit tests
├── assets/                    # logo
├── docs/                      # banner, demo GIF, screenshots
└── .github/workflows/         # CI: runs the tests on every push
```

## Built with

**Python** · **NumPy** · **pandas** · **scikit-learn** (logistic regression for GA fitness only) · **Plotly** · **Streamlit**

## Acknowledgements

The dataset is the [UCI Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease) dataset, from Janosi, Steinbrunn, Pfisterer and Detrano (1988). The clinical cut-offs follow the AHA/ACC 2017 (blood pressure), NCEP ATP III (cholesterol) and ADA (glucose) guidelines.

## License

Released under the [MIT License](LICENSE).
