from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. PATHS + PAGE CONFIG
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "wildfire_model.joblib"

st.set_page_config(
    page_title="Wildfire Risk Estimator",
    page_icon="🔥",
    layout="wide",
)


def html(markup: str):
    """Render HTML without Streamlit's markdown turning indents into code blocks."""
    flat = " ".join(line.strip() for line in markup.splitlines())
    st.markdown(flat, unsafe_allow_html=True)


# --------------------------------------------------
# 2. STYLE
# --------------------------------------------------

html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --ink: #1D2A24;
  --ink-soft: #55645B;
  --paper: #F1F2EC;
  --card: #FBFBF8;
  --line: #D9DDD2;
  --ember: #C2410C;
  --ember-soft: #F9E3D8;
  --pine: #2F6B4F;
  --pine-soft: #DCEBE2;
  --amber: #B7791F;
}

html, body, [class*="css"], .stApp {
  font-family: 'IBM Plex Sans', sans-serif;
  color: var(--ink);
}
.stApp { background: var(--paper); }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }

h1, h2, h3, .display { font-family: 'Bricolage Grotesque', sans-serif; letter-spacing: -0.02em; }

/* Hero */
.hero-title { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800;
  font-size: clamp(2.2rem, 5vw, 3.6rem); line-height: 1.02; margin: 0; letter-spacing: -0.035em; }
.hero-sub { color: var(--ink-soft); font-size: 1.05rem; max-width: 56ch; margin: .8rem 0 0 0; line-height: 1.55; }
.hero-chips { display: flex; gap: .5rem; flex-wrap: wrap; margin-top: 1.1rem; }
.chip { background: var(--card); border: 1px solid var(--line); border-radius: 999px;
  padding: .28rem .8rem; font-size: .82rem; color: var(--ink-soft); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid var(--line); margin-top: 1.4rem; }
.stTabs [data-baseweb="tab"] { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700;
  font-size: 1.02rem; padding: .7rem 0; background: transparent; }
.stTabs [aria-selected="true"] { color: var(--ember); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--ember); height: 3px; }

/* Cards */
.card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 1.2rem 1.4rem; }
.group-title { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.25rem; margin: 1.4rem 0 .2rem 0; }
.group-note { color: var(--ink-soft); font-size: .92rem; margin: 0 0 .6rem 0; }

/* Result */
.result { border-radius: 22px; padding: 1.6rem 1.5rem 1.4rem 1.5rem; border: 1px solid var(--line); background: var(--card); }
.result.fire { background: var(--ember-soft); border-color: #EBC2AE; }
.result.safe { background: var(--pine-soft); border-color: #BCD8C7; }
.verdict { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.9rem;
  line-height: 1.05; letter-spacing: -0.03em; margin: .2rem 0 .4rem 0; text-align: center; }
.verdict-sub { text-align: center; color: var(--ink-soft); font-size: .95rem; margin: 0 0 1.1rem 0; line-height: 1.45; }
.gauge { display: block; margin: 0 auto; width: 100%; max-width: 330px; }
.score-row { margin-top: .75rem; }
.score-head { display: flex; justify-content: space-between; font-size: .9rem; font-weight: 500; margin-bottom: .25rem; }
.track { height: 8px; background: rgba(29,42,36,.1); border-radius: 999px; overflow: hidden; }
.fill { height: 100%; border-radius: 999px; }
.note { font-size: .8rem; color: var(--ink-soft); margin-top: 1rem; line-height: 1.45; }

/* Stat tiles */
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .9rem; margin: 1rem 0 1.6rem 0; }
.tile { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 1rem 1.1rem; }
.tile-val { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.9rem; letter-spacing: -0.03em; }
.tile-lab { color: var(--ink-soft); font-size: .88rem; margin-top: .1rem; }

/* Comparison bars */
.cmp-row { display: grid; grid-template-columns: 150px 1fr; gap: 1rem; align-items: center; padding: .65rem 0; border-bottom: 1px solid var(--line); }
.cmp-row:last-child { border-bottom: none; }
.cmp-name { font-weight: 600; font-size: .95rem; }
.cmp-bar { display: flex; align-items: center; gap: .7rem; margin: .18rem 0; font-size: .82rem; color: var(--ink-soft); }
.cmp-bar .track { flex: 1; }
.cmp-bar span.v { width: 56px; text-align: right; font-variant-numeric: tabular-nums; color: var(--ink); font-weight: 500; }
.legend { display: flex; gap: 1.2rem; font-size: .85rem; color: var(--ink-soft); margin-bottom: .4rem; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: .4rem; }

/* Confusion matrix */
.cm { display: grid; grid-template-columns: 110px 1fr 1fr; gap: .5rem; align-items: stretch; max-width: 560px; }
.cm .h { font-size: .85rem; color: var(--ink-soft); display: flex; align-items: center; justify-content: center; text-align: center; padding: .3rem; }
.cm .cell { border-radius: 8px; padding: 1.1rem .8rem; text-align: center; }
.cm .num { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 2rem; letter-spacing: -0.03em; }
.cm .cap { font-size: .8rem; color: var(--ink-soft); }
.ok { background: var(--pine-soft); }
.bad { background: var(--ember-soft); }

/* Info grid */
.kv { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: .8rem; }
.kv div { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: .8rem 1rem; }
.kv b { display: block; font-size: .8rem; font-weight: 500; color: var(--ink-soft); margin-bottom: .15rem; }
.kv span { font-weight: 600; }

/* Buttons */
.stButton > button { border-radius: 999px; border: 1px solid var(--line); background: var(--card);
  color: var(--ink); font-weight: 500; padding: .45rem 1rem; transition: border-color .15s, color .15s; }
.stButton > button:hover { border-color: var(--ember); color: var(--ember); }
.stButton > button:focus-visible { outline: 3px solid var(--ember); outline-offset: 2px; }

@media (max-width: 720px) { .cmp-row { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
""")


# --------------------------------------------------
# 3. LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.info("Place wildfire_model.joblib inside the models folder.")
    st.stop()

try:
    artifact = load_model()
    model = artifact["model"]
    feature_names = artifact["feature_names"]
    class_names = artifact["class_names"]
    positive_class = artifact["positive_class"]
    model_name = artifact["model_name"]
except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()


# --------------------------------------------------
# 4. FEATURE CONFIG
# --------------------------------------------------

FEATURES = {
    "Temperature": dict(label="Temperature", unit="°C", lo=0.0, hi=50.0, step=0.5, default=25.0,
                        group="Weather", help="Air temperature in degrees Celsius."),
    "RH": dict(label="Relative humidity", unit="%", lo=0.0, hi=100.0, step=1.0, default=50.0,
               group="Weather", help="Relative humidity, 0 to 100%."),
    "Ws": dict(label="Wind speed", unit="km/h", lo=0.0, hi=60.0, step=0.5, default=10.0,
               group="Weather", help="Wind speed."),
    "Rain": dict(label="Rainfall", unit="mm", lo=0.0, hi=50.0, step=0.1, default=0.0,
                 group="Weather", help="Rainfall."),
    "FFMC": dict(label="FFMC", unit="", lo=0.0, hi=100.0, step=0.5, default=80.0,
                 group="Fire-weather indices", help="Fine Fuel Moisture Code: moisture of litter and fine fuels."),
    "DMC": dict(label="DMC", unit="", lo=0.0, hi=300.0, step=0.5, default=20.0,
                group="Fire-weather indices", help="Duff Moisture Code: moisture of loosely packed organic layers."),
    "DC": dict(label="DC", unit="", lo=0.0, hi=900.0, step=1.0, default=100.0,
               group="Fire-weather indices", help="Drought Code: long-term dryness of deep organic layers."),
    "ISI": dict(label="ISI", unit="", lo=0.0, hi=60.0, step=0.1, default=5.0,
                group="Fire-weather indices", help="Initial Spread Index: expected rate of fire spread."),
    "BUI": dict(label="BUI", unit="", lo=0.0, hi=300.0, step=0.5, default=25.0,
                group="Fire-weather indices", help="Buildup Index: total fuel available for burning."),
}

GROUP_NOTES = {
    "Weather": "Conditions you can read from a weather station.",
    "Fire-weather indices": "Fuel-dryness and spread codes from the Canadian Fire Weather system.",
}

PRESETS = {
    "Cool and damp": dict(Temperature=18.0, RH=80.0, Ws=8.0, Rain=6.0, FFMC=45.0, DMC=5.0, DC=20.0, ISI=0.5, BUI=6.0),
    "Typical day": {k: v["default"] for k, v in FEATURES.items()},
    "Hot and dry": dict(Temperature=36.0, RH=30.0, Ws=18.0, Rain=0.0, FFMC=90.0, DMC=45.0, DC=180.0, ISI=12.0, BUI=50.0),
}

for name, cfg in FEATURES.items():
    st.session_state.setdefault(f"in_{name}", cfg["default"])


def apply_preset(values):
    for key, val in values.items():
        st.session_state[f"in_{key}"] = val


# --------------------------------------------------
# 5. HELPERS
# --------------------------------------------------

def gauge_svg(score: float, color: str) -> str:
    arc_len = 282.74  # pi * radius(90)
    filled = max(0.0, min(1.0, score)) * arc_len
    return f"""
    <svg class="gauge" viewBox="0 0 220 135" role="img" aria-label="Fire score {score*100:.0f} percent">
      <path d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="rgba(29,42,36,.12)" stroke-width="16" stroke-linecap="round"/>
      <path d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round"
            stroke-dasharray="{filled:.2f} {arc_len}"/>
      <text x="110" y="100" text-anchor="middle" font-family="Bricolage Grotesque, sans-serif"
            font-weight="800" font-size="42" fill="#1D2A24">{score*100:.0f}%</text>
      <text x="110" y="124" text-anchor="middle" font-family="IBM Plex Sans, sans-serif"
            font-size="12" fill="#55645B">fire score</text>
    </svg>
    """


def to_float(text: str) -> float:
    return float(text.replace("%", "")) / 100 if text.endswith("%") else float(text)


# --------------------------------------------------
# 6. HERO
# --------------------------------------------------

html(f"""
<h1 class="hero-title">Wildfire risk estimator</h1>
<p class="hero-sub">Set the weather and fuel conditions. The model tells you whether they match
historical fire or no-fire records, and updates as you move each slider.</p>
<div class="hero-chips">
  <span class="chip">{model_name}</span>
  <span class="chip">{len(feature_names)} input features</span>
  <span class="chip">1,215 historical records</span>
</div>
""")

tab_predict, tab_perf, tab_about = st.tabs(["Predict", "Model performance", "About the model"])


# --------------------------------------------------
# 7. PREDICT TAB
# --------------------------------------------------

with tab_predict:

    st.write("")
    st.caption("Start from a scenario, then adjust any value.")
    p_cols = st.columns([1, 1, 1, 3])
    for col, (label, values) in zip(p_cols, PRESETS.items()):
        with col:
            st.button(label, on_click=apply_preset, args=(values,), use_container_width=True, key=f"preset_{label}")

    left, right = st.columns([3, 2], gap="large")

    input_values = {}

    with left:
        for group in ["Weather", "Fire-weather indices"]:
            members = [f for f in feature_names if FEATURES.get(f, {}).get("group") == group]
            if not members:
                continue

            html(f'<div class="group-title">{group}</div><p class="group-note">{GROUP_NOTES[group]}</p>')

            cols = st.columns(2, gap="medium")
            for i, feature in enumerate(members):
                cfg = FEATURES[feature]
                label = f'{cfg["label"]} ({cfg["unit"]})' if cfg["unit"] else cfg["label"]
                fmt = "%.0f" if cfg["step"] >= 1 else "%.1f"
                with cols[i % 2]:
                    input_values[feature] = st.slider(
                        label,
                        min_value=cfg["lo"],
                        max_value=cfg["hi"],
                        step=cfg["step"],
                        format=fmt,
                        help=cfg["help"],
                        key=f"in_{feature}",
                    )

        # Any feature the model expects that is not configured above
        extras = [f for f in feature_names if f not in FEATURES]
        if extras:
            html('<div class="group-title">Other inputs</div>')
            cols = st.columns(3)
            for i, feature in enumerate(extras):
                with cols[i % 3]:
                    input_values[feature] = st.number_input(feature, value=0.0, step=0.1, key=f"in_{feature}")

    # ---- Prediction (live) ----
    input_df = pd.DataFrame(
        [[input_values[f] for f in feature_names]], columns=feature_names
    )
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    probability_dict = dict(zip(class_names, probabilities))

    is_fire = prediction == positive_class
    fire_score = float(probability_dict.get(positive_class, max(probabilities)))

    if is_fire:
        css, verdict, color = "fire", "Fire predicted", "#C2410C"
        sub = "These conditions match historical fire occurrences."
    else:
        css, verdict, color = "safe", "No fire predicted", "#2F6B4F"
        sub = "These conditions match historical non-fire records."

    bars = ""
    for name in class_names:
        s = float(probability_dict[name])
        bar_color = "#C2410C" if name == positive_class else "#2F6B4F"
        bars += f"""
        <div class="score-row">
          <div class="score-head"><span>{str(name).capitalize()}</span><span>{s*100:.1f}%</span></div>
          <div class="track"><div class="fill" style="width:{s*100:.1f}%;background:{bar_color}"></div></div>
        </div>
        """

    with right:
        st.write("")
        html(f"""
        <div class="result {css}">
          {gauge_svg(fire_score, color)}
          <div class="verdict" style="color:{color}">{verdict}</div>
          <p class="verdict-sub">{sub}</p>
          {bars}
          <p class="note">Scores are model estimates, not calibrated real-world probabilities.
          This is an educational tool, not an operational wildfire warning system.</p>
        </div>
        """)

        with st.expander("View submitted values"):
            st.dataframe(input_df, hide_index=True, use_container_width=True)


# --------------------------------------------------
# 8. PERFORMANCE TAB
# --------------------------------------------------

test_metrics = {
    "Accuracy": "86.85%",
    "Fire precision": "87.37%",
    "Fire recall": "87.37%",
    "Fire F1-score": "87.37%",
    "ROC-AUC": "0.9526",
}
cv_metrics = {
    "Accuracy": "84.63%",
    "Fire precision": "86.42%",
    "Fire recall": "87.06%",
    "Fire F1-score": "83.19%",
    "ROC-AUC": "0.9866",
}

with tab_perf:

    st.write("")
    st.caption("Results from the model evaluation report, on the 30% random test split.")

    tiles = "".join(
        f'<div class="tile"><div class="tile-val">{v}</div><div class="tile-lab">{k}</div></div>'
        for k, v in test_metrics.items()
    )
    html(f'<div class="tiles">{tiles}</div>')

    c1, c2 = st.columns([3, 2], gap="large")

    with c1:
        html('<div class="group-title" style="margin-top:0">Random test vs region-aware validation</div>')
        html("""
        <p class="group-note">Region-aware validation holds out whole regions, so it is the tougher check.</p>
        <div class="legend">
          <span><i class="dot" style="background:#C2410C"></i>Random test</span>
          <span><i class="dot" style="background:#2F6B4F"></i>Region-aware CV</span>
        </div>
        """)
        rows = ""
        for metric in test_metrics:
            a, b = to_float(test_metrics[metric]), to_float(cv_metrics[metric])
            rows += f"""
            <div class="cmp-row">
              <div class="cmp-name">{metric}</div>
              <div>
                <div class="cmp-bar"><div class="track"><div class="fill" style="width:{a*100:.1f}%;background:#C2410C"></div></div><span class="v">{test_metrics[metric]}</span></div>
                <div class="cmp-bar"><div class="track"><div class="fill" style="width:{b*100:.1f}%;background:#2F6B4F"></div></div><span class="v">{cv_metrics[metric]}</span></div>
              </div>
            </div>
            """
        html(f'<div class="card">{rows}</div>')

    with c2:
        html('<div class="group-title" style="margin-top:0">Confusion matrix</div>')
        html('<p class="group-note">Logistic regression without FWI, random test set.</p>')
        html("""
        <div class="cm">
          <div></div><div class="h">Predicted fire</div><div class="h">Predicted not fire</div>
          <div class="h">Actual fire</div>
          <div class="cell ok"><div class="num">166</div><div class="cap">Fires detected</div></div>
          <div class="cell bad"><div class="num">24</div><div class="cap">Fires missed</div></div>
          <div class="h">Actual not fire</div>
          <div class="cell bad"><div class="num">24</div><div class="cap">False alarms</div></div>
          <div class="cell ok"><div class="num">151</div><div class="cap">Non-fires identified</div></div>
        </div>
        """)


# --------------------------------------------------
# 9. ABOUT TAB
# --------------------------------------------------

with tab_about:

    st.write("")
    html(f"""
    <div class="kv">
      <div><b>Selected model</b><span>{model_name}</span></div>
      <div><b>Target variable</b><span>Classes</span></div>
      <div><b>Positive class</b><span>{positive_class}</span></div>
      <div><b>Dataset records</b><span>1,215</span></div>
      <div><b>Training features</b><span>9 (FWI excluded)</span></div>
      <div><b>Random test split</b><span>70% train / 30% test</span></div>
      <div><b>Validation</b><span>5-fold region-aware CV</span></div>
    </div>
    """)

    html('<div class="group-title">What each input means</div>')
    glossary = pd.DataFrame(
        [
            {"Feature": f, "Meaning": FEATURES[f]["help"],
             "Unit": FEATURES[f]["unit"] or "index"}
            for f in feature_names if f in FEATURES
        ]
    )
    st.dataframe(glossary, hide_index=True, use_container_width=True)

    st.info(
        "The model was trained on historical wildfire data. Performance may vary across "
        "regions and years, and it has not been validated for real-time wildfire warnings."
    )

st.write("")
st.caption("Wildfire Risk Estimator · Machine Learning Project")