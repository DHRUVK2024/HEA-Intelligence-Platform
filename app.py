import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import base64

try:
    from streamlit_echarts import st_echarts
    HAS_ECHARTS = True
except ImportError:
    HAS_ECHARTS = False

from hea_prediction import HEAModelPipeline, parse_formula, calculate_features, feature_names
import corrosion_engine

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HEA Intelligence Platform",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── STATE VARIABLES ────────────────────────────────────────────────────────
for k, v in {
    "page": "input",
    "formula_val": "Al1Co1Cr1Fe1Ni1",
    "temp_val": 25.0,
    "grain_val": 50.0,
    "proc_val": "CAST",
    "new_comp_cache": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─── PREMIUM CYBERPUNK CSS (MATCHES SCREENSHOTS) ─────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

/* ── Global Reset ── */
*, *::before, *::after { box-sizing: border-box !important; }
header, footer, #MainMenu, .stDeployButton { visibility: hidden !important; display: none !important; }
.main .block-container {
    padding: 1.5rem 2rem 3rem !important;
    max-width: 1280px !important;
}

html, body, .stApp, .main {
    background-color: #080c16 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    color: #e2e8f0 !important;
}

/* ── Typography ── */
p, span, div, li, label {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #8492a6 !important;
}
h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #e2e8f0 !important;
    font-weight: 700 !important;
}

/* ── Subtitle ── */
.hea-subtitle {
    text-align: center;
    color: #64748b !important;
    font-size: 0.9rem !important;
    margin-bottom: 2rem !important;
    margin-top: -0.5rem !important;
}

/* ── Section Header ── */
.section-label {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.18em !important;
    text-transform: uppercase !important;
    color: #22d3c8 !important;
    margin-bottom: 1.4rem !important;
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, #1e293b, transparent);
}

/* ── Cards ── */
.hea-card {
    background: #0d1221 !important;
    border: 1px solid #1e293b !important;
    border-radius: 12px !important;
    padding: 1.6rem !important;
    position: relative !important;
    overflow: hidden !important;
    margin-bottom: 1.25rem !important;
}
.hea-card::before {
    content: '';
    position: absolute;
    inset: 0;
    border-radius: 12px;
    background: radial-gradient(ellipse at 0% 0%, rgba(34,211,200,0.04), transparent 60%);
    pointer-events: none;
}
.hea-card-title {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    color: #64748b !important;
    margin-bottom: 1.2rem !important;
    padding-bottom: 0.75rem !important;
    border-bottom: 1px solid #1e293b !important;
}

/* ── Custom Navigation Bar ── */
.hea-nav {
    background: #0d1221 !important;
    border: 1px solid #1e293b !important;
    border-radius: 12px !important;
    padding: 6px !important;
    margin-bottom: 2rem !important;
}
.hea-nav .stButton > button {
    background: transparent !important;
    color: #64748b !important;
    border: none !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    padding: 10px 0 !important;
    border-radius: 8px !important;
    transition: all 0.2s ease !important;
}
.hea-nav .stButton > button:hover {
    color: #e2e8f0 !important;
    background: #1e293b !important;
}
.active-btn .stButton > button {
    background: rgba(34, 211, 200, 0.08) !important;
    color: #22d3c8 !important;
    border: 1px solid rgba(34, 211, 200, 0.3) !important;
    box-shadow: 0 0 20px rgba(34, 211, 200, 0.08) !important;
}

/* ── KPI Grid ── */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1.5rem; }
.kpi-card {
    background: #0d1221 !important;
    border: 1px solid #1e293b !important;
    border-radius: 12px !important;
    padding: 1.3rem 1.5rem !important;
    position: relative !important;
    overflow: hidden !important;
}
.kpi-card::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 12px 12px 0 0;
}
.kpi-card.blue::after  { background: linear-gradient(90deg, transparent, #22d3c8, transparent); }
.kpi-card.amber::after { background: linear-gradient(90deg, transparent, #f59e0b, transparent); }
.kpi-card.purple::after{ background: linear-gradient(90deg, transparent, #86efac, transparent); }
.kpi-card.green::after { background: linear-gradient(90deg, transparent, #fb7185, transparent); }

.kpi-label {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    color: #64748b !important;
    margin-bottom: 0.55rem !important;
}
.kpi-val {
    font-family: 'Space Mono', monospace !important;
    font-size: 1.9rem !important;
    font-weight: 700 !important;
    color: #e2e8f0 !important;
    line-height: 1.1 !important;
    display: flex !important;
    align-items: baseline !important;
}
.kpi-unit {
    font-size: 0.8rem !important;
    color: #64748b !important;
    margin-left: 4px !important;
}
.kpi-sub {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.62rem !important;
    color: #64748b !important;
    margin-top: 0.4rem !important;
}

/* ── Custom Risk Pills ── */
.risk-badge {
    display: inline-block !important;
    margin-top: 0.5rem !important;
    font-size: 0.65rem !important;
    font-weight: 700 !important;
    padding: 3px 12px !important;
    border-radius: 20px !important;
    font-family: 'Space Mono', monospace !important;
    text-transform: uppercase !important;
}
.risk-low { background: rgba(134, 239, 172, 0.08) !important; color: #86efac !important; border: 1px solid rgba(134, 239, 172, 0.2) !important; }
.risk-med { background: rgba(245, 158, 11, 0.08) !important; color: #f59e0b !important; border: 1px solid rgba(245, 158, 11, 0.2) !important; }
.risk-high { background: rgba(251, 113, 133, 0.08) !important; color: #fb7185 !important; border: 1px solid rgba(251, 113, 133, 0.2) !important; }

/* ── Enforcing Space Mono on Inputs & Labels ── */
div[data-testid="stWidgetLabel"] p, label, .stSlider > label, .stTextInput label, .stNumberInput label, .stSelectbox label {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.65rem !important;
    color: #64748b !important;
    text-transform: uppercase !important;
    letter-spacing: 0.14em !important;
}
input, select {
    font-family: 'Space Mono', monospace !important;
    color: #e2e8f0 !important;
}
div[data-testid="stSliderVal"] {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.88rem !important;
    color: #e2e8f0 !important;
}

/* ── Text Inputs ── */
.stTextInput > div > div > input,
.stNumberInput > div > div > input {
    background-color: #07090f !important;
    border: 1px solid #1e293b !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 0.85rem !important;
}
.stSelectbox > div > div {
    background-color: #07090f !important;
    border: 1px solid #1e293b !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}

/* ── Sliders ── */
.stSlider > div > div > div > div { background-color: #22d3c8 !important; }
.stSlider > div > div > div { background-color: #1e293b !important; }

/* ── Run Prediction Engine Button ── */
.run-btn-wrap .stButton > button {
    background: linear-gradient(135deg, #0e3a3a, #0e2a33) !important;
    border: 1px solid rgba(34, 211, 200, 0.3) !important;
    color: #22d3c8 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 700 !important;
    padding: 0.88rem 2rem !important;
    border-radius: 10px !important;
    width: 100% !important;
    box-shadow: 0 0 24px rgba(34, 211, 200, 0.08) !important;
    transition: all 0.2s ease !important;
}
.run-btn-wrap .stButton > button:hover {
    background: linear-gradient(135deg, #0f4040, #0f3040) !important;
    box-shadow: 0 0 36px rgba(34, 211, 200, 0.18) !important;
    transform: translateY(-1px) !important;
}

/* ── Passivating Pills ── */
.film-pill {
    background: rgba(34, 211, 200, 0.06) !important;
    border: 1px solid rgba(34, 211, 200, 0.18) !important;
    border-radius: 8px !important;
    padding: 6px 14px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
    color: #22d3c8 !important;
    display: inline-block !important;
    margin: 4px !important;
}

/* ── Empty State ── */
.empty-state {
    text-align: center !important;
    padding: 5rem 2rem !important;
    background: #0d1221 !important;
    border: 1px dashed #1e293b !important;
    border-radius: 14px !important;
}
.empty-state .icon { font-size: 3rem !important; margin-bottom: 1rem !important; }
.empty-state h3 { font-size: 1.05rem !important; margin-bottom: 0.5rem !important; color: #e2e8f0 !important; }
.empty-state p { font-size: 0.85rem !important; color: #64748b !important; }
</style>
""", unsafe_allow_html=True)

# ─── HEADER (CYBERPUNK STYLE) ────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; padding: 2rem 0 1rem 0;">
    <div style="font-family: 'Space Mono', monospace; font-size: 0.65rem; letter-spacing: 0.22em; color: #22d3c8; text-transform: uppercase; margin-bottom: 0.8rem; opacity: 0.8;">⚗️ MATERIALS INTELLIGENCE · V2.0</div>
    <h1 style="font-size: 2.8rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.03em; margin: 0 0 0.5rem 0; color:#e2e8f0 !important;">
        HEA <span style="background: linear-gradient(135deg, #22d3c8, #67e8f9, #86efac); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Intelligence</span> Platform
    </h1>
    <div class="hea-subtitle">Al-powered yield strength prediction & physics-informed corrosion analysis for High-Entropy Alloys</div>
</div>
""", unsafe_allow_html=True)

# ─── LOAD BACKEND ────────────────────────────────────────────────────────────
@st.cache_resource
def load_backend():
    pipeline = HEAModelPipeline("MPEA_dataset.csv")
    pipeline.preprocess()
    pipeline.train_and_validate()
    return pipeline

try:
    with st.spinner("Initializing prediction engines…"):
        pipeline = load_backend()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# ─── NAVIGATION (Styled as a single bar matching the screenshot) ─────────────
st.markdown('<div class="hea-nav">', unsafe_allow_html=True)
nav1, nav2, nav3 = st.columns(3)
p = st.session_state.page

with nav1:
    st.markdown(f'<div class="{"active-btn" if p=="input" else "inactive-btn"}">', unsafe_allow_html=True)
    if st.button("🧪 Alloy Design", key="btn_nav_input", use_container_width=True):
        st.session_state.page = "input"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

with nav2:
    st.markdown(f'<div class="{"active-btn" if p=="results" else "inactive-btn"}">', unsafe_allow_html=True)
    if st.button("📊 Prediction Results", key="btn_nav_results", use_container_width=True):
        st.session_state.page = "results"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

with nav3:
    st.markdown(f'<div class="{"active-btn" if p=="data" else "inactive-btn"}">', unsafe_allow_html=True)
    if st.button("🔬 Dataset Analytics", key="btn_nav_data", use_container_width=True):
        st.session_state.page = "data"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ALLOY DESIGN
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "input":
    st.markdown('<div class="section-label">Alloy Configuration</div>', unsafe_allow_html=True)
    
    col_left, col_right = st.columns(2, gap="large")
    
    with col_left:
        st.markdown('<div class="hea-card"><div class="hea-card-title">⚙️ System Parameters</div>', unsafe_allow_html=True)
        formula = st.text_input("Chemical Formula", value=st.session_state.formula_val, placeholder="e.g. Al1Co1Cr1Fe1Ni1")
        st.session_state.formula_val = formula
        
        c1, c2 = st.columns(2)
        with c1:
            st.session_state.temp_val = st.number_input("Temperature (°C)", min_value=0.0, max_value=2000.0, value=st.session_state.temp_val, step=10.0)
        with c2:
            st.session_state.grain_val = st.number_input("Grain Size (μm)", min_value=0.1, max_value=5000.0, value=st.session_state.grain_val)
            
        st.session_state.proc_val = st.selectbox("Processing Method", ["CAST", "ANNEAL", "FORGED", "OTHER"], index=["CAST", "ANNEAL", "FORGED", "OTHER"].index(st.session_state.proc_val))
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col_right:
        comp = parse_formula(st.session_state.formula_val)
        if comp:
            st.markdown('<div class="hea-card"><div class="hea-card-title">🎚️ Composition Fine-Tune</div>', unsafe_allow_html=True)
            new_comp = {}
            for el, val in comp.items():
                new_comp[el] = st.slider(f"{el}", 0.0, 2.0, float(val), 0.05, key=f"s_{el}")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            new_comp = None
            st.warning("⚠️ Invalid formula format. Try: Al1Co1Cr1Fe1Ni1")

    st.markdown("<br>", unsafe_allow_html=True)
    if new_comp:
        st.markdown('<div class="run-btn-wrap">', unsafe_allow_html=True)
        if st.button("⚡ Run Prediction Engine", key="btn_execute_prediction", use_container_width=True):
            st.session_state.new_comp_cache = new_comp
            st.session_state.page = "results"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICTION RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "results":
    if not st.session_state.new_comp_cache:
        st.markdown("""
        <div class="empty-state">
          <div class="icon">⚗️</div>
          <h3>No prediction run yet</h3>
          <p>Go to the <strong>Alloy Design</strong> tab, configure parameters, and click <em>Run Prediction Engine</em>.</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown('<div class="section-label">Prediction Output</div>', unsafe_allow_html=True)
        
        nc = st.session_state.new_comp_cache
        total = sum(nc.values())
        comp_norm = {k: v / total for k, v in nc.items()}
        
        # Calculate features & predictions
        base_feats = calculate_features(comp_norm, float(st.session_state.temp_val))
        input_df = pd.DataFrame([base_feats], columns=feature_names)
        input_df["Grain_Size"] = float(st.session_state.grain_val)
        
        method = "CAST" if "CAST" in st.session_state.proc_val else ("ANNEAL" if "ANNEAL" in st.session_state.proc_val else "OTHER")
        proc_vec = pipeline.enc_proc.transform([[method]])
        proc_cols = pipeline.enc_proc.get_feature_names_out(["Proc"])
        proc_df = pd.DataFrame(proc_vec, columns=proc_cols)
        final_vec = pd.concat([input_df, proc_df], axis=1)
        
        pred_ys = pipeline.model.predict(final_vec)[0]
        vec_val = base_feats[0]
        delta_r = base_feats[2]
        delta_x = base_feats[4]
        s_mix = base_feats[6]
        
        corr_score = corrosion_engine.calculate_corrosion_score(comp_norm, vec_val, s_mix, delta_x)
        risk_lbl, risk_color = corrosion_engine.get_risk_level(corr_score)
        phase_lbl = "BCC — Hard" if vec_val < 6.87 else ("FCC — Soft" if vec_val > 8.0 else "Mixed Phase")
        
        risk_cls = "risk-low" if corr_score >= 65.0 else ("risk-medium" if corr_score >= 40.0 else "risk-high")
        
        # ── KPI GRID ─────────────────────────────────────────────────────────
        st.markdown(f"""
        <div class="kpi-grid">
          <div class="kpi-card blue">
            <div class="kpi-label">Yield Strength</div>
            <div class="kpi-val">{pred_ys:.0f} <span class="kpi-unit">MPa</span></div>
          </div>
          <div class="kpi-card amber">
            <div class="kpi-label">Corrosion Score</div>
            <div class="kpi-val">{corr_score:.1f} <span class="kpi-unit">/100</span></div>
            <div><span class="risk-badge {risk_cls}">{risk_lbl}</span></div>
          </div>
          <div class="kpi-card purple">
            <div class="kpi-label">Crystal Phase</div>
            <div class="kpi-val" style="font-size:1.15rem; padding-top:4px;">{phase_lbl}</div>
          </div>
          <div class="kpi-card green">
            <div class="kpi-label">VEC</div>
            <div class="kpi-val">{vec_val:.2f}</div>
            <div class="kpi-sub">Valence Electron Conc.</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<hr>", unsafe_allow_html=True)
        
        # ── CHARTS ───────────────────────────────────────────────────────────
        c_pie, c_radar = st.columns(2, gap="large")
        with c_pie:
            st.markdown('<div class="hea-card"><div class="hea-card-title">🧪 Normalised Composition</div>', unsafe_allow_html=True)
            fig_pie = px.pie(
                values=list(comp_norm.values()),
                names=list(comp_norm.keys()),
                color_discrete_sequence=["#22d3c8","#f59e0b","#86efac","#fb7185","#818cf8","#fda4af","#67e8f9"],
                hole=0.42
            )
            fig_pie.update_traces(
                textfont=dict(color="#e2e8f0", size=13, family="Space Mono"),
                marker=dict(line=dict(color="#07090f", width=2))
            )
            # Match the screenshot layout completely
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Space Mono", color="#64748b"),
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="center",
                    x=0.5,
                    font=dict(color="#64748b", size=11)
                ),
                margin=dict(t=30,b=10,l=10,r=10)
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with c_radar:
            st.markdown('<div class="hea-card"><div class="hea-card-title">📡 Physical Properties Radar</div>', unsafe_allow_html=True)
            if HAS_ECHARTS:
                st_echarts({
                    "backgroundColor": "transparent",
                    "radar": {
                        "indicator": [
                            {"name": "VEC", "max": 12},
                            {"name": "Lattice δ (%)", "max": 10},
                            {"name": "S_mix (R)", "max": 2},
                            {"name": "Δχ", "max": 0.5},
                            {"name": "Corr./20", "max": 5}
                        ],
                        "splitArea": {"areaStyle": {"color": ["#07090f", "#0d1221"]}},
                        "axisLine": {"lineStyle": {"color": "#1e293b"}},
                        "splitLine": {"lineStyle": {"color": "#1e293b"}},
                        "axisName": {"color": "#64748b", "fontSize": 11, "fontFamily": "Space Mono"},
                    },
                    "series": [{"type": "radar", "data": [{
                        "value": [
                            round(float(vec_val), 2), 
                            round(float(delta_r), 2),
                            round(float(s_mix / 8.314), 2), 
                            round(float(delta_x), 2),
                            round(float(corr_score / 20.0), 2)
                        ],
                        "name": "Current Alloy",
                        "areaStyle": {"color": "rgba(34,211,200,0.08)"},
                        "lineStyle": {"color": "#22d3c8", "width": 2},
                        "itemStyle": {"color": "#22d3c8", "borderColor": "#22d3c8", "borderWidth": 2},
                        "symbol": "circle", "symbolSize": 6,
                    }]}]
                }, height="290px")
            else:
                st.info("Install streamlit-echarts for radar chart support.")
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<hr>", unsafe_allow_html=True)
        
        # ── PASSIVE FILMS ────────────────────────────────────────────────────
        st.markdown('<div class="hea-card"><div class="hea-card-title">🛡️ Passive Film Analysis</div>', unsafe_allow_html=True)
        films = corrosion_engine.get_passive_films(comp_norm)
        if films:
            pills = "".join(f'<span class="film-pill">🛡️ <b>{f["element"]}</b> → {f["compound"]}</span>' for f in films)
            st.markdown(f'<div style="margin-bottom:1rem">{pills}</div>', unsafe_allow_html=True)
            for f in films:
                with st.expander(f'  {f["element"]} — {f["compound"]} layer details'):
                    st.write(f["desc"])
        else:
            st.warning("No significant passivating elements detected (Cr, Al, Ti, Ni) at ≥ 5 at%.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # ── EXPERT ASSESSMENT ────────────────────────────────────────────────
        st.markdown('<div class="hea-card"><div class="hea-card-title">📝 Expert Materials Assessment</div>', unsafe_allow_html=True)
        expert_txt = corrosion_engine.generate_expert_assessment(pred_ys, phase_lbl, corr_score, comp_norm)
        st.info(expert_txt)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # ── REPORT DOWNLOAD ──────────────────────────────────────────────────
        report_md = f"""# HEA Report — {st.session_state.formula_val}
Date: 2026-06-22

## Inputs
- Formula: {st.session_state.formula_val}
- Temperature: {st.session_state.temp_val} °C | Grain: {st.session_state.grain_val} μm | Process: {st.session_state.proc_val}

## Predictions
- Yield Strength: {pred_ys:.1f} MPa
- Crystal Structure: {phase_lbl} (VEC: {vec_val:.2f})
- Lattice Distortion: {delta_r:.2f} % | Mixing Entropy: {s_mix:.2f} R
- Corrosion Score: {corr_score:.1f}/100 — {risk_lbl}
- Passive Films: {", ".join(f["compound"] for f in films) if films else "None"}

## Expert Assessment
{expert_txt}
"""
        b64 = base64.b64encode(report_md.encode()).decode()
        st.markdown(
            f'<a href="data:file/markdown;base64,{b64}" download="HEA_Report_{st.session_state.formula_val}.md" '
            f'style="display:inline-flex;align-items:center;gap:8px;background:linear-gradient(135deg,#0e3a3a,#0e2a33);color:#22d3c8;font-weight:700;padding:10px 24px;border-radius:8px;text-decoration:none;font-size:0.88rem;font-family:\'Space Grotesk\',sans-serif;border:1px solid rgba(34,211,200,0.3);box-shadow:0 4px 16px rgba(0,0,0,0.4);margin-top:0.5rem;">'
            f'📥 &nbsp;Download Engineering Report (.md)</a>',
            unsafe_allow_html=True
        )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATASET ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "data":
    st.markdown('<div class="section-label">Dataset Exploratory Analytics</div>', unsafe_allow_html=True)
    
    df = pipeline.X_final.copy()
    if pipeline.y is None:
        st.error("Target dataset is missing.")
    else:
        df["YS (MPa)"] = pipeline.y.values
        
        # Base plotly layout to match screenshots (dark theme, blue points)
        PLOTLY_THEME = dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0d1221",
            font=dict(family="Space Mono", color="#64748b", size=10),
            xaxis=dict(gridcolor="#1e293b", zerolinecolor="#1e293b", tickcolor="#64748b"),
            yaxis=dict(gridcolor="#1e293b", zerolinecolor="#1e293b", tickcolor="#64748b"),
            margin=dict(t=40, b=40, l=45, r=20),
        )
        
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown('<div class="hea-card"><div class="hea-card-title">VEC vs Yield Strength</div>', unsafe_allow_html=True)
            fig = px.scatter(df, x="VEC_mean", y="YS (MPa)", color="YS (MPa)", color_continuous_scale=[[0,"#0d1221"],[0.5,"#22d3c8"],[1,"#f59e0b"]], opacity=0.8)
            fig.update_traces(marker=dict(size=6))
            fig.update_layout(**PLOTLY_THEME)
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with c2:
            st.markdown('<div class="hea-card"><div class="hea-card-title">Temperature vs Yield Strength</div>', unsafe_allow_html=True)
            fig = px.scatter(df, x="Temperature", y="YS (MPa)", color="YS (MPa)", color_continuous_scale=[[0,"#0d1221"],[0.5,"#86efac"],[1,"#f59e0b"]], opacity=0.8)
            fig.update_traces(marker=dict(size=6))
            fig.update_layout(**PLOTLY_THEME)
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        st.markdown("<hr>", unsafe_allow_html=True)
        
        c3, c4 = st.columns(2, gap="large")
        with c3:
            st.markdown('<div class="hea-card"><div class="hea-card-title">Yield Strength Distribution</div>', unsafe_allow_html=True)
            fig = px.histogram(df, x="YS (MPa)", nbins=35, color_discrete_sequence=["#22d3c8"])
            fig.update_layout(**PLOTLY_THEME)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with c4:
            st.markdown('<div class="hea-card"><div class="hea-card-title">Feature Correlation Matrix</div>', unsafe_allow_html=True)
            num_cols = [c for c in df.columns if df[c].dtype in [np.float64, np.int64]]
            fig = px.imshow(df[num_cols].corr(), text_auto=".1f", aspect="auto", color_continuous_scale=[[0,"#fb7185"],[0.5,"#0d1221"],[1,"#22d3c8"]])
            fig.update_layout(**PLOTLY_THEME)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)