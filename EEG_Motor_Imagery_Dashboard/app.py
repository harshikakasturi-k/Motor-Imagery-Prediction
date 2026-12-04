"""
app.py
------
EEG Motor Imagery Classification Dashboard
A premium, medical-grade Streamlit interface for a CSP + Linear SVM
Brain-Computer Interface pipeline (BCI Competition IV Dataset 2a).

Run with:
    streamlit run app.py
"""

import time
import base64

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

import utils

# ==========================================================================
# PAGE CONFIG
# ==========================================================================

st.set_page_config(
    page_title="EEG Motor Imagery Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================================
# CSS INJECTION
# ==========================================================================

def load_css(path: str):
    with open(path, "r") as f:
        css = f.read()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

try:
    load_css("style.css")
except FileNotFoundError:
    st.warning("style.css not found — running with default Streamlit styling.")

PLOTLY_TEMPLATE = "plotly_dark"
PLOT_BG = "rgba(0,0,0,0)"
PAPER_BG = "rgba(0,0,0,0)"
FONT_COLOR = "#EAEBF6"
CYAN = "#00D4FF"
INDIGO = "#6C63FF"
VIOLET = "#A855F7"
MAGENTA = "#EC4899"
EMERALD = "#10B981"
AMBER = "#F59E0B"

# ==========================================================================
# SESSION STATE
# ==========================================================================

if "result" not in st.session_state:
    st.session_state.result = None
if "uploaded_name" not in st.session_state:
    st.session_state.uploaded_name = None
if "page" not in st.session_state:
    st.session_state.page = "Home"

# ==========================================================================
# MODEL LOADING (cached)
# ==========================================================================

@st.cache_resource(show_spinner=False)
def get_models():
    return utils.load_models()

models_ok = utils.models_available()

# ==========================================================================
# SIDEBAR
# ==========================================================================

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-mark">🧠</div>
            <div class="brand-text">
                EEG Motor Imagery
                <small>Dashboard v1.0</small>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        ["Home", "Dataset", "Prediction", "Model", "About", "Developer"],
        label_visibility="collapsed",
        key="nav_radio",
    )
    st.session_state.page = page

    st.markdown(
        """
        <div class="sidebar-meta-card">
            <div class="meta-title">Algorithm</div>
            <div class="sidebar-meta-row"><span class="k">Feature Extraction</span><span class="v">CSP</span></div>
            <div class="sidebar-meta-row"><span class="k">Classifier</span><span class="v">Linear SVM</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-meta-card">
            <div class="meta-title">Dataset</div>
            <div class="sidebar-meta-row"><span class="k">Source</span><span class="v">BCI IV 2a</span></div>
            <div class="sidebar-meta-row"><span class="k">Channels</span><span class="v">22</span></div>
            <div class="sidebar-meta-row"><span class="k">Sampling</span><span class="v">250 Hz</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="sidebar-meta-card">
            <div class="meta-title">System Status</div>
            <div class="sidebar-meta-row">
                <span class="k">Models</span>
                <span class="status-chip {'ok' if models_ok else 'err'}">
                    {'● Loaded' if models_ok else '● Missing'}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================================================
# SHARED UI HELPERS
# ==========================================================================

def section_header(number: str, title: str):
    st.markdown(
        f"""
        <div class="section-header">
            <span class="num">{number}</span>
            <h3>{title}</h3>
            <div class="line"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(icon, label, value, suffix=""):
    return f"""
        <div class="metric-card">
            <div class="m-icon">{icon}</div>
            <div class="m-label">{label}</div>
            <div class="m-value">{value} <small>{suffix}</small></div>
        </div>
    """


def render_hero():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow"><span class="dot"></span> BCI PIPELINE ONLINE</div>
            <h1 class="hero-title">🧠 EEG Motor Imagery <span class="accent">Classification Dashboard</span></h1>
            <p class="hero-subtitle">Brain-Computer Interface using Machine Learning — decoding left vs. right
            hand motor imagery from raw EEG using Common Spatial Patterns and a Linear SVM classifier.</p>
            <div class="hero-badges">
                <span class="badge">🐍 Python</span>
                <span class="badge">🧬 MNE</span>
                <span class="badge">📐 CSP</span>
                <span class="badge">🤖 SVM</span>
                <span class="badge">⚡ Streamlit</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    st.markdown(
        """
        <div class="app-footer">
            <div>
                <div class="f-brand">🧠 EEG Motor Imagery Classification Dashboard</div>
                <div class="f-sub">
                    Developed by <strong style="color:#EAEBF6;">Harshika Rao Kasturi</strong> — ECE Student<br>
                    Brain-Computer Interface · Machine Learning
                </div>
            </div>
            <div class="f-tags">
                <span class="badge">CSP</span>
                <span class="badge">Linear SVM</span>
                <span class="badge">MNE-Python</span>
                <span class="badge">BCI IV 2a</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pipeline_status_bar(stage_status: dict):
    stages = [
        ("EEG Loaded", "📥"),
        ("Filtering", "🎚️"),
        ("Event Extraction", "🏷️"),
        ("Epoch Creation", "✂️"),
        ("CSP Feature Extraction", "📐"),
        ("Prediction Complete", "✅"),
    ]
    html = '<div class="pipeline-track">'
    for name, icon in stages:
        done = stage_status.get(name, False)
        circle_class = "step-circle" if done else "step-circle pending"
        html += f"""
        <div class="pipeline-step">
            <div class="step-connector"></div>
            <div class="{circle_class}">{icon if done else "•"}</div>
            <div class="step-label">{name}</div>
        </div>
        """
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def empty_state(message: str, icon: str = "📁"):
    st.markdown(
        f"""
        <div class="glass-card" style="text-align:center; padding:50px 20px;">
            <div style="font-size:38px; margin-bottom:12px;">{icon}</div>
            <div style="color:var(--text-secondary); font-size:14px;">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================================================
# PAGE: HOME
# ==========================================================================

def page_home():
    render_hero()

    section_header("01", "Upload EEG Recording")

    col_upload, col_info = st.columns([2, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Drag and drop a .gdf EEG file here, or click to browse",
            type=["gdf"],
            help="BCI Competition IV Dataset 2a — 22-channel EEG, 250 Hz sampling rate.",
        )

        if uploaded_file is not None:
            if not models_ok:
                st.error(
                    "⚠️ Model files not found. Please place `csp_model.pkl` and "
                    "`svm_model.pkl` inside the `models/` directory before running predictions."
                )
            else:
                is_new_file = st.session_state.uploaded_name != uploaded_file.name
                if is_new_file or st.session_state.result is None:
                    file_bytes = uploaded_file.getvalue()

                    progress_bar = st.progress(0, text="Initializing pipeline…")
                    status_placeholder = st.empty()

                    def progress_callback(stage, frac):
                        progress_bar.progress(frac, text=f"{stage}…")
                        status_placeholder.markdown(
                            f'<span class="subtle-text">✓ {stage}</span>',
                            unsafe_allow_html=True,
                        )

                    try:
                        with st.spinner("Loading models…"):
                            csp_model, svm_model = get_models()

                        result = utils.run_full_pipeline(
                            file_bytes, uploaded_file.name,
                            csp_model, svm_model,
                            progress_callback=progress_callback,
                        )
                        st.session_state.result = result
                        st.session_state.uploaded_name = uploaded_file.name
                        progress_bar.progress(1.0, text="Pipeline complete ✅")
                        time.sleep(0.3)
                        progress_bar.empty()
                        status_placeholder.empty()
                        st.success(f"✅ **{uploaded_file.name}** processed successfully — "
                                   f"{result.n_epochs} trials classified.")
                    except utils.PipelineError as e:
                        progress_bar.empty()
                        status_placeholder.empty()
                        st.error(f"❌ Pipeline error: {e}")
                        st.session_state.result = None
                    except Exception as e:  # noqa: BLE001
                        progress_bar.empty()
                        status_placeholder.empty()
                        st.error(f"❌ Unexpected error while processing file: {e}")
                        st.session_state.result = None
                else:
                    st.info(f"📄 Using cached results for **{uploaded_file.name}**. "
                            "Upload a different file to re-run the pipeline.")

    with col_info:
        st.markdown(
            """
            <div class="info-panel">
                <h4>📋 File Requirements</h4>
                <p>Format: <strong>.gdf</strong><br>
                Channels: 22 EEG<br>
                Sampling Rate: 250 Hz<br>
                Source: BCI Competition IV 2a</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="info-panel" style="border-left-color:#A855F7;">
                <h4>🎯 Classes Detected</h4>
                <p><strong>Left Hand</strong> Motor Imagery<br>
                <strong>Right Hand</strong> Motor Imagery</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    result = st.session_state.result

    if result is not None:
        section_header("02", "Pipeline Status")
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        pipeline_status_bar(result.stage_status)
        st.markdown("</div>", unsafe_allow_html=True)

        section_header("03", "Prediction Summary")
        summary = utils.summarize_predictions(result)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
                <div class="pred-card left">
                    <div class="p-label">🫲 Left Hand Predictions</div>
                    <div class="p-value">{summary['left']}</div>
                    <div class="p-sub">{summary['left']/summary['total']*100:.1f}% of trials</div>
                </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
                <div class="pred-card right">
                    <div class="p-label">🫱 Right Hand Predictions</div>
                    <div class="p-value">{summary['right']}</div>
                    <div class="p-sub">{summary['right']/summary['total']*100:.1f}% of trials</div>
                </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
                <div class="pred-card total">
                    <div class="p-label">📊 Total Trials</div>
                    <div class="p-value">{summary['total']}</div>
                    <div class="p-sub">epochs classified</div>
                </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
                <div class="pred-card time">
                    <div class="p-label">⏱️ Prediction Time</div>
                    <div class="p-value">{summary['time_sec']:.2f}s</div>
                    <div class="p-sub">end-to-end runtime</div>
                </div>""", unsafe_allow_html=True)

        section_header("04", "Result Charts")
        render_charts(result)

    else:
        section_header("02", "Awaiting Input")
        empty_state("Upload a .gdf file above to run the full CSP + SVM classification pipeline.", "🧠")


def render_charts(result):
    df = utils.build_prediction_dataframe(result)
    tab1, tab2, tab3 = st.tabs(["🥧 Distribution", "📊 Left vs Right", "📈 Trial Sequence"])

    with tab1:
        counts = df["Prediction"].value_counts().reset_index()
        counts.columns = ["Class", "Count"]
        fig = px.pie(
            counts, names="Class", values="Count", hole=0.55,
            color="Class",
            color_discrete_map={"Left Hand": CYAN, "Right Hand": VIOLET},
        )
        fig.update_traces(textfont_size=13, marker=dict(line=dict(color=PAPER_BG, width=3)))
        fig.update_layout(
            template=PLOTLY_TEMPLATE, plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
            font_color=FONT_COLOR, legend_title=None, margin=dict(t=20, b=20, l=10, r=10),
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        counts = df["Prediction"].value_counts().reindex(["Left Hand", "Right Hand"]).fillna(0).reset_index()
        counts.columns = ["Class", "Count"]
        fig = go.Figure(go.Bar(
            x=counts["Class"], y=counts["Count"],
            marker_color=[CYAN, VIOLET],
            text=counts["Count"], textposition="outside",
        ))
        fig.update_layout(
            template=PLOTLY_TEMPLATE, plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
            font_color=FONT_COLOR, margin=dict(t=20, b=20, l=10, r=10), height=380,
            yaxis_title="Number of Trials", xaxis_title=None,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        y_numeric = df["Prediction"].map({"Left Hand": 0, "Right Hand": 1})
        fig = go.Figure(go.Scatter(
            x=df["Trial Number"], y=y_numeric, mode="lines+markers",
            line=dict(color=CYAN, width=2),
            marker=dict(
                size=8,
                color=[CYAN if v == 0 else VIOLET for v in y_numeric],
                line=dict(width=1, color=PAPER_BG),
            ),
        ))
        fig.update_layout(
            template=PLOTLY_TEMPLATE, plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
            font_color=FONT_COLOR, margin=dict(t=20, b=20, l=10, r=10), height=380,
            yaxis=dict(tickmode="array", tickvals=[0, 1], ticktext=["Left Hand", "Right Hand"]),
            xaxis_title="Trial Number",
        )
        st.plotly_chart(fig, use_container_width=True)

# ==========================================================================
# PAGE: DATASET
# ==========================================================================

def page_dataset():
    st.markdown("## 📊 Dataset Information")
    st.markdown(
        '<p class="subtle-text">Recording metadata and interactive signal viewer for the uploaded EEG file.</p>',
        unsafe_allow_html=True,
    )

    result = st.session_state.result

    if result is None:
        empty_state("Upload a .gdf file on the Home page to view dataset details.", "📁")
        return

    section_header("01", "Recording Metadata")
    grid_html = '<div class="metric-grid">'
    grid_html += metric_card("📄", "Filename", result.filename[:18] + ("…" if len(result.filename) > 18 else ""))
    grid_html += metric_card("📡", "Channels", result.n_channels)
    grid_html += metric_card("⚡", "Sampling Freq", f"{result.sfreq:.0f}", "Hz")
    grid_html += metric_card("🧩", "Epochs", result.n_epochs)
    grid_html += metric_card("⏱️", "Duration", utils.format_duration(result.duration_sec))
    grid_html += metric_card("🎯", "Classes", "2", "(L/R)")
    grid_html += "</div>"
    st.markdown(grid_html, unsafe_allow_html=True)

    section_header("02", "Interactive EEG Signal Viewer")
    st.markdown(
        '<p class="subtle-text">First 10 seconds of the filtered recording (8–30 Hz band-pass). '
        'Use the legend to isolate channels, and scroll/drag to zoom.</p>',
        unsafe_allow_html=True,
    )

    max_ch = st.slider("Channels to display", min_value=1, max_value=min(22, result.n_channels),
                        value=min(8, result.n_channels))

    preview_df = utils.get_eeg_preview_dataframe(result.raw, seconds=10.0, max_channels=22)
    channels_to_plot = preview_df.columns[1:1 + max_ch]

    fig = go.Figure()
    palette = px.colors.sample_colorscale(
        [[0, "#00D4FF"], [0.5, "#6C63FF"], [1, "#EC4899"]],
        [i / max(1, len(channels_to_plot) - 1) for i in range(len(channels_to_plot))],
    )
    offset_step = preview_df[channels_to_plot].abs().to_numpy().max() * 2.2 if len(channels_to_plot) else 1
    for i, ch in enumerate(channels_to_plot):
        fig.add_trace(go.Scatter(
            x=preview_df["time"], y=preview_df[ch] + i * offset_step,
            mode="lines", name=ch, line=dict(width=1.3, color=palette[i]),
        ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE, plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
        font_color=FONT_COLOR, height=520, margin=dict(t=20, b=30, l=10, r=10),
        xaxis_title="Time (s)", yaxis=dict(showticklabels=False, title="Amplitude (offset per channel)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    section_header("03", "About This Dataset")
    with st.expander("📚 BCI Competition IV — Dataset 2a", expanded=False):
        st.markdown(
            """
            The **BCI Competition IV Dataset 2a** is a widely used benchmark for motor-imagery
            based brain-computer interfaces. It contains EEG recordings from 9 subjects performing
            four motor imagery tasks (left hand, right hand, both feet, tongue), recorded with 22
            Ag/AgCl EEG electrodes and 3 EOG channels at a 250 Hz sampling rate. This dashboard
            focuses on the **binary left-hand vs. right-hand** classification task.
            """
        )


# ==========================================================================
# PAGE: PREDICTION
# ==========================================================================

def page_prediction():
    st.markdown("## 🎯 Prediction Results")
    st.markdown(
        '<p class="subtle-text">Trial-by-trial classification output from the CSP + Linear SVM pipeline.</p>',
        unsafe_allow_html=True,
    )

    result = st.session_state.result
    if result is None:
        empty_state("Upload a .gdf file on the Home page to generate predictions.", "🎯")
        return

    summary = utils.summarize_predictions(result)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="pred-card left"><div class="p-label">🫲 Left Hand</div>
            <div class="p-value">{summary['left']}</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="pred-card right"><div class="p-label">🫱 Right Hand</div>
            <div class="p-value">{summary['right']}</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="pred-card total"><div class="p-label">📊 Total</div>
            <div class="p-value">{summary['total']}</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="pred-card time"><div class="p-label">⏱️ Runtime</div>
            <div class="p-value">{summary['time_sec']:.2f}s</div></div>""", unsafe_allow_html=True)

    section_header("01", "Trial-by-Trial Predictions")
    df = utils.build_prediction_dataframe(result)

    search = st.text_input("🔍 Search predictions (e.g. 'Left', 'Right', trial number)", "")
    filtered_df = df
    if search:
        mask = df.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False))
        filtered_df = df[mask.any(axis=1)]

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=380,
        column_config={
            "Trial Number": st.column_config.NumberColumn("Trial #", width="small"),
            "Prediction": st.column_config.TextColumn("Prediction", width="medium"),
        },
    )

    section_header("02", "Export Results")
    csv_bytes = utils.dataframe_to_csv_bytes(df)
    st.download_button(
        label="⬇️ Download Predictions as CSV",
        data=csv_bytes,
        file_name=f"predictions_{result.filename.replace('.gdf', '')}.csv",
        mime="text/csv",
    )

    section_header("03", "Confusion Matrix")
    st.markdown(
        """
        <div class="info-panel" style="border-left-color:#F59E0B;">
            <h4>⚠️ Ground Truth Not Available</h4>
            <p>A confusion matrix requires labeled ground-truth trials. Since uploaded recordings
            are unlabeled real-world sessions, this panel activates automatically when a labeled
            evaluation file is supplied.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    placeholder_matrix = np.array([[0, 0], [0, 0]])
    fig = px.imshow(
        placeholder_matrix, text_auto=True,
        x=["Pred: Left", "Pred: Right"], y=["True: Left", "True: Right"],
        color_continuous_scale=[[0, "#0b0e1a"], [1, "#6C63FF"]],
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE, plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
        font_color=FONT_COLOR, height=320, margin=dict(t=10, b=10, l=10, r=10),
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig, use_container_width=True)

# ==========================================================================
# PAGE: MODEL
# ==========================================================================

def page_model():
    st.markdown("## 🤖 Model Information")
    st.markdown(
        '<p class="subtle-text">Pipeline architecture and current model status.</p>',
        unsafe_allow_html=True,
    )

    section_header("01", "Pipeline Configuration")
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    rows = [
        ("🧠", "Model Name", "Support Vector Machine"),
        ("📐", "Feature Extraction", "Common Spatial Patterns (CSP)"),
        ("📏", "Kernel", "Linear"),
        ("🎚️", "Preprocessing", "Band-pass Filter 8–30 Hz"),
        ("📡", "Input Channels", "22 EEG"),
        ("⚡", "Sampling Rate", "250 Hz"),
    ]
    for icon, k, v in rows:
        st.markdown(
            f"""<div class="model-row">
                    <span class="mr-key">{icon} {k}</span>
                    <span class="mr-val">{v}</span>
                </div>""",
            unsafe_allow_html=True,
        )
    status_html = (
        '<span class="status-chip ok">● Loaded</span>' if models_ok
        else '<span class="status-chip err">● Missing</span>'
    )
    st.markdown(
        f"""<div class="model-row">
                <span class="mr-key">🟢 Model Status</span>
                <span class="mr-val">{status_html}</span>
            </div>""",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    section_header("02", "How the Pipeline Works")
    steps = [
        ("1", "Load Raw EEG", "Read the uploaded .gdf recording using MNE-Python's GDF reader."),
        ("2", "Channel Selection", "Retain only the 22 EEG channels, discarding EOG/stim channels."),
        ("3", "Band-Pass Filter", "Apply an 8–30 Hz FIR filter to isolate mu and beta rhythms relevant to motor imagery."),
        ("4", "Event Extraction", "Parse annotations to locate motor-imagery cue onsets."),
        ("5", "Epoching", "Segment continuous EEG into fixed-length trial epochs around each cue."),
        ("6", "CSP Transform", "Project epochs onto spatial filters that maximize variance between left/right classes."),
        ("7", "SVM Classification", "Classify CSP features using a pre-trained linear support vector machine."),
    ]
    for num, title, desc in steps:
        st.markdown(
            f"""
            <div class="model-row">
                <span class="mr-key"><span class="mono" style="color:var(--cyan);">{num}</span> &nbsp; {title}</span>
                <span class="subtle-text" style="max-width:55%; text-align:right;">{desc}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==========================================================================
# PAGE: ABOUT
# ==========================================================================

def page_about():
    st.markdown("## 📚 About the Technology")
    st.markdown(
        '<p class="subtle-text">Background on EEG, Common Spatial Patterns, and Support Vector Machines.</p>',
        unsafe_allow_html=True,
    )

    section_header("01", "About EEG")
    st.markdown(
        """
        <div class="glass-card">
        <p>Electroencephalography (EEG) records electrical activity generated by neuronal firing
        in the brain, captured non-invasively via electrodes placed on the scalp. During motor
        imagery — mentally rehearsing a movement without executing it — EEG signals over the
        sensorimotor cortex show characteristic power changes in the mu (8–12 Hz) and beta
        (13–30 Hz) frequency bands, known as event-related desynchronization (ERD) and
        synchronization (ERS). These patterns form the basis for motor-imagery BCIs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header("02", "About CSP")
    st.markdown(
        """
        <div class="glass-card">
        <p>Common Spatial Patterns (CSP) is a supervised spatial filtering technique that learns
        a set of linear combinations of EEG channels which maximize the variance for one class
        while minimizing it for the other. For left vs. right hand motor imagery, CSP filters
        amplify the contralateral ERD pattern, producing compact, highly discriminative features
        for classification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header("03", "About SVM")
    st.markdown(
        """
        <div class="glass-card">
        <p>A Support Vector Machine (SVM) with a linear kernel finds the optimal hyperplane that
        separates CSP feature vectors belonging to the two motor-imagery classes with maximum
        margin. Linear SVMs are well suited to CSP log-variance features, offering strong
        generalization even with the modest dataset sizes typical of BCI experiments.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header("04", "Future Scope")
    st.markdown(
        """
        <div class="glass-card">
        <ul style="margin:0; padding-left:20px; line-height:1.9; color:var(--text-secondary);">
            <li>Extend to 4-class motor imagery (left hand, right hand, feet, tongue)</li>
            <li>Integrate deep learning models (EEGNet, ShallowConvNet) for end-to-end learning</li>
            <li>Add real-time streaming inference from live EEG hardware</li>
            <li>Subject-specific calibration and transfer learning across sessions</li>
            <li>Confidence-aware rejection of low-certainty trials</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================================================
# PAGE: DEVELOPER
# ==========================================================================

def page_developer():
    st.markdown("## 👩‍💻 Developer")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown(
            """
            <div class="glass-card" style="text-align:center; padding:36px 20px;">
                <div style="width:84px; height:84px; border-radius:50%; margin:0 auto 16px auto;
                    background:linear-gradient(135deg,#6C63FF,#00D4FF); display:flex;
                    align-items:center; justify-content:center; font-size:34px; color:white;
                    box-shadow:0 0 30px rgba(0,212,255,0.35);">HK</div>
                <div style="font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:18px; color:var(--text-primary);">
                    Harshika Rao Kasturi</div>
                <div class="subtle-text" style="margin-top:4px;">ECE Student</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="glass-card">
                <h4 style="margin-top:0;">Project Focus</h4>
                <p style="line-height:1.8;">
                This dashboard was built as an applied Brain-Computer Interface project,
                combining signal processing (MNE-Python), spatial filtering (CSP), and
                machine learning (Linear SVM) to classify motor imagery from raw EEG —
                packaged into a production-style interface suitable for demonstration,
                coursework, and portfolio use.
                </p>
                <div class="hero-badges" style="margin-top:14px;">
                    <span class="badge">Brain-Computer Interface</span>
                    <span class="badge">Machine Learning</span>
                    <span class="badge">Signal Processing</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==========================================================================
# ROUTER
# ==========================================================================

PAGES = {
    "Home": page_home,
    "Dataset": page_dataset,
    "Prediction": page_prediction,
    "Model": page_model,
    "About": page_about,
    "Developer": page_developer,
}

PAGES[st.session_state.page]()

render_footer()
