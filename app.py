"""Interactive Streamlit Preliminary Diagnosis Tool for HAM10000 Dermatological Lesions.

Combines dermoscopic skin lesion imaging (EfficientNetB4 @ 380x380) with patient
clinical metadata (age, sex, anatomical site) through ``src.predict.DermatologyPredictor``.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend for Streamlit plotting

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import (  # noqa: E402
    BEST_MODEL_FILENAME,
    IMG_SIZE,
    MODELS_DIR,
    PREPROCESSOR_FILENAME,
    PROCESSED_DATA_DIR,
)
from src.predict import (  # noqa: E402
    LOCALIZATION_OPTIONS,
    SEX_OPTIONS,
    DermatologyPredictor,
)

# Clinical risk palette: (pill_bg, pill_text, accent_color)
RISK_STYLES: Dict[str, Tuple[str, str, str]] = {
    "High": ("#FEF2F2", "#B91C1C", "#DC2626"),
    "Moderate": ("#FFFBEB", "#B45309", "#D97706"),
    "Low": ("#F0FDFA", "#0F766E", "#0F766E"),
    "Invalid": ("#FEF2F2", "#991B1B", "#DC2626"),
}


def _inject_styles() -> None:
    """Inject a refined light-first clinical design system with smooth transitions."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            :root {
                --bg-canvas: #F8FAFC;
                --bg-surface: #FFFFFF;
                --border-hairline: #E2E8F0;
                --border-strong: #CBD5E1;
                --text-primary: #0F172A;
                --text-secondary: #475569;
                --text-muted: #64748B;
                --accent-teal: #0F766E;
                --accent-teal-hover: #115E59;
                --accent-teal-soft: #F0FDFA;
                --accent-sky: #0284C7;
                --accent-sky-soft: #F0F9FF;
            }

            /* Smooth entrance & progress animations */
            @keyframes fadeSlideIn {
                from {
                    opacity: 0;
                    transform: translateY(8px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }

            @keyframes barExpand {
                from {
                    width: 0%;
                }
            }

            .fade-in {
                animation: fadeSlideIn 0.35s cubic-bezier(0.16, 1, 0.3, 1) both;
            }
            .fade-in-delay-1 {
                animation: fadeSlideIn 0.35s cubic-bezier(0.16, 1, 0.3, 1) 0.06s both;
            }
            .fade-in-delay-2 {
                animation: fadeSlideIn 0.35s cubic-bezier(0.16, 1, 0.3, 1) 0.12s both;
            }

            /* Global light clinical canvas & typography */
            html, body, .stApp {
                background-color: var(--bg-canvas) !important;
                color: var(--text-primary) !important;
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
                -webkit-font-smoothing: antialiased;
            }

            /* Hide default Streamlit chrome while preserving sidebar toggle */
            [data-testid="stDecoration"],
            [data-testid="stToolbar"],
            #MainMenu,
            footer {
                display: none !important;
            }

            header[data-testid="stHeader"] {
                background-color: transparent !important;
                height: 2.25rem;
            }

            .block-container {
                padding: 2rem 3rem 3rem 3rem !important;
                max-width: 1200px !important;
            }

            /* Sidebar surface & subtle hairline separation */
            section[data-testid="stSidebar"] {
                background-color: var(--bg-surface) !important;
                border-right: 1px solid var(--border-hairline) !important;
            }

            section[data-testid="stSidebar"] > div:first-child {
                padding-top: 1.5rem;
                padding-left: 1.25rem;
                padding-right: 1.25rem;
            }

            .sidebar-brand {
                font-size: 1.05rem;
                font-weight: 700;
                color: var(--text-primary);
                letter-spacing: -0.015em;
                margin-bottom: 0.15rem;
            }

            .sidebar-subtitle {
                font-size: 0.8rem;
                color: var(--text-muted);
                margin-bottom: 1.25rem;
            }

            .sidebar-section-label {
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: var(--text-secondary);
                margin: 0.25rem 0 0.65rem 0;
            }

            .sidebar-divider {
                height: 1px;
                background-color: var(--border-hairline);
                margin: 1.25rem 0;
            }

            .sidebar-spec-note {
                font-size: 0.78rem;
                color: var(--text-muted);
                line-height: 1.5;
            }

            .sidebar-spec-note code {
                background-color: #F1F5F9;
                color: var(--text-primary);
                padding: 0.1rem 0.35rem;
                border-radius: 4px;
                font-size: 0.75rem;
            }

            /* Smooth hover/focus transitions on sidebar widgets */
            [data-testid="stSidebar"] .stButton > button {
                background-color: var(--bg-surface) !important;
                color: var(--text-primary) !important;
                border: 1px solid var(--border-strong) !important;
                border-radius: 8px !important;
                font-weight: 500 !important;
                font-size: 0.86rem !important;
                padding: 0.45rem 0.85rem !important;
                transition: background-color 0.2s ease, border-color 0.2s ease,
                            color 0.2s ease, transform 0.2s ease !important;
            }

            [data-testid="stSidebar"] .stButton > button:hover {
                background-color: var(--accent-teal-soft) !important;
                border-color: var(--accent-teal) !important;
                color: var(--accent-teal) !important;
            }

            [data-testid="stSidebar"] .stButton > button:focus-visible {
                outline: 2px solid var(--accent-teal) !important;
                outline-offset: 2px !important;
            }

            [data-testid="stFileUploaderDropzone"] {
                background-color: var(--bg-canvas) !important;
                border: 1px dashed var(--border-strong) !important;
                border-radius: 10px !important;
                padding: 0.85rem !important;
                transition: border-color 0.2s ease, background-color 0.2s ease !important;
            }

            [data-testid="stFileUploaderDropzone"]:hover {
                border-color: var(--accent-teal) !important;
                background-color: var(--accent-teal-soft) !important;
            }

            [data-testid="stFileUploaderDropzone"] button {
                border-radius: 6px !important;
                border: 1px solid var(--border-strong) !important;
                background-color: var(--bg-surface) !important;
                color: var(--text-primary) !important;
                transition: border-color 0.2s ease, color 0.2s ease !important;
            }

            [data-testid="stFileUploaderDropzone"] button:hover {
                border-color: var(--accent-teal) !important;
                color: var(--accent-teal) !important;
            }

            [data-testid="stCameraInput"] {
                border-radius: 10px !important;
                overflow: hidden;
                transition: border-color 0.2s ease !important;
            }

            [data-testid="stCameraInput"] button {
                border-radius: 7px !important;
                transition: background-color 0.2s ease, border-color 0.2s ease, color 0.2s ease !important;
            }

            /* Selectbox & slider polish */
            div[data-baseweb="select"] > div {
                background-color: var(--bg-surface) !important;
                border: 1px solid var(--border-hairline) !important;
                border-radius: 8px !important;
                transition: border-color 0.2s ease !important;
            }

            div[data-baseweb="select"] > div:hover {
                border-color: var(--accent-teal) !important;
            }

            /* Expander polish */
            [data-testid="stExpander"] {
                background-color: var(--bg-surface) !important;
                border: 1px solid var(--border-hairline) !important;
                border-radius: 8px !important;
                transition: border-color 0.2s ease !important;
            }

            [data-testid="stExpander"]:hover {
                border-color: var(--border-strong) !important;
            }

            /* Compact Header Bar */
            .header-block {
                margin-bottom: 1.15rem;
            }

            .eyebrow-badge {
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: var(--accent-teal);
                background-color: var(--accent-teal-soft);
                border: 1px solid #CCFBF1;
                padding: 0.24rem 0.65rem;
                border-radius: 999px;
                margin-bottom: 0.65rem;
            }

            .app-title {
                font-size: 1.8rem;
                font-weight: 700;
                color: var(--text-primary);
                letter-spacing: -0.025em;
                line-height: 1.2;
                margin: 0 0 0.3rem 0;
            }

            .app-subtitle {
                font-size: 0.94rem;
                color: var(--text-secondary);
                margin: 0;
                line-height: 1.45;
            }

            /* Subtle inline disclaimer & demo notices */
            .disclaimer-strip {
                border-left: 3px solid #D97706;
                background-color: #FFFBEB;
                color: #78350F;
                padding: 0.68rem 1rem;
                border-radius: 6px;
                margin: 0.85rem 0 0.75rem 0;
                font-size: 0.84rem;
                line-height: 1.5;
            }

            .demo-strip {
                border-left: 3px solid var(--accent-sky);
                background-color: var(--accent-sky-soft);
                color: #0C4A6E;
                padding: 0.68rem 1rem;
                border-radius: 6px;
                margin: 0 0 1rem 0;
                font-size: 0.84rem;
                line-height: 1.5;
            }

            .demo-strip code {
                background-color: rgba(2, 132, 199, 0.1);
                color: #075985;
                padding: 0.1rem 0.35rem;
                border-radius: 4px;
                font-size: 0.8rem;
            }

            .section-hairline {
                height: 1px;
                background-color: var(--border-hairline);
                margin: 1.4rem 0 1.6rem 0;
            }

            /* Intentional Empty-State 3-Step Onboarding Strip */
            .onboarding-heading {
                font-size: 0.75rem;
                font-weight: 600;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: var(--text-muted);
                margin-bottom: 0.9rem;
            }

            .onboarding-grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 1.5rem;
                margin-bottom: 1.75rem;
            }

            @media (max-width: 820px) {
                .onboarding-grid {
                    grid-template-columns: 1fr;
                }
            }

            .step-item {
                background-color: var(--bg-surface);
                border: 1px solid var(--border-hairline);
                border-top: 2px solid var(--accent-teal);
                border-radius: 8px;
                padding: 1.15rem 1.2rem;
                transition: border-color 0.2s ease, transform 0.2s ease;
            }

            .step-item:hover {
                border-color: var(--border-strong);
                border-top-color: var(--accent-sky);
                transform: translateY(-1px);
            }

            .step-num {
                font-size: 0.74rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                color: var(--accent-teal);
                margin-bottom: 0.45rem;
            }

            .step-title {
                font-size: 0.98rem;
                font-weight: 600;
                color: var(--text-primary);
                margin-bottom: 0.35rem;
            }

            .step-desc {
                font-size: 0.85rem;
                color: var(--text-secondary);
                line-height: 1.55;
            }

            .guidelines-grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 1.25rem;
                padding-top: 1.15rem;
                border-top: 1px solid var(--border-hairline);
            }

            @media (max-width: 820px) {
                .guidelines-grid {
                    grid-template-columns: 1fr;
                }
            }

            .guideline-label {
                font-size: 0.76rem;
                font-weight: 600;
                color: var(--text-primary);
                margin-bottom: 0.25rem;
            }

            .guideline-text {
                font-size: 0.82rem;
                color: var(--text-secondary);
                line-height: 1.5;
            }

            /* Results View Typography & Components */
            .panel-kicker {
                font-size: 0.74rem;
                font-weight: 600;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: var(--text-muted);
                margin-bottom: 0.75rem;
            }

            [data-testid="stImage"] img {
                border-radius: 10px !important;
                border: 1px solid var(--border-hairline) !important;
            }

            .meta-strip {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem 1.1rem;
                padding: 0.75rem 0.9rem;
                margin-top: 0.65rem;
                background-color: var(--bg-surface);
                border: 1px solid var(--border-hairline);
                border-radius: 8px;
                font-size: 0.82rem;
                color: var(--text-secondary);
            }

            .meta-strip strong {
                color: var(--text-primary);
                font-weight: 600;
            }

            .diagnosis-name {
                font-size: 1.6rem;
                font-weight: 700;
                color: var(--text-primary);
                letter-spacing: -0.02em;
                line-height: 1.25;
                margin: 0 0 0.2rem 0;
            }

            .diagnosis-code {
                font-size: 0.8rem;
                font-weight: 600;
                color: var(--text-muted);
                letter-spacing: 0.07em;
                text-transform: uppercase;
                margin-bottom: 1rem;
            }

            .kpi-row {
                display: flex;
                align-items: flex-end;
                justify-content: space-between;
                gap: 1.5rem;
                margin-bottom: 0.7rem;
            }

            .kpi-label {
                font-size: 0.75rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: var(--text-muted);
                margin-bottom: 0.2rem;
            }

            .kpi-value {
                font-size: 1.85rem;
                font-weight: 700;
                color: var(--text-primary);
                line-height: 1.05;
                font-variant-numeric: tabular-nums;
            }

            .risk-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                padding: 0.3rem 0.8rem;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.82rem;
                letter-spacing: 0.01em;
                transition: background-color 0.25s ease, color 0.25s ease, border-color 0.25s ease;
            }

            .risk-dot {
                width: 7px;
                height: 7px;
                border-radius: 50%;
                display: inline-block;
            }

            .confidence-track {
                width: 100%;
                height: 8px;
                background-color: #E2E8F0;
                border-radius: 999px;
                overflow: hidden;
                margin: 0.35rem 0 1.15rem 0;
            }

            .confidence-fill {
                height: 100%;
                border-radius: 999px;
                transition: width 0.5s ease-out;
                animation: barExpand 0.55s cubic-bezier(0.16, 1, 0.3, 1) both;
            }

            .triage-strip {
                border-left: 3px solid var(--accent-teal);
                background-color: var(--bg-surface);
                border-top: 1px solid var(--border-hairline);
                border-right: 1px solid var(--border-hairline);
                border-bottom: 1px solid var(--border-hairline);
                padding: 0.8rem 1rem;
                border-radius: 6px;
                font-size: 0.88rem;
                color: var(--text-primary);
                line-height: 1.55;
                margin-bottom: 1.1rem;
            }

            .triage-strip-label {
                font-size: 0.74rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: var(--text-secondary);
                margin-bottom: 0.25rem;
            }

            .clinical-description-label {
                font-size: 0.78rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: var(--text-muted);
                margin-bottom: 0.3rem;
            }

            .clinical-description {
                font-size: 0.9rem;
                color: var(--text-secondary);
                line-height: 1.6;
                margin: 0;
            }

            /* Refined OOD Rejection Panel */
            .ood-panel {
                background-color: #FEF2F2;
                border: 1px solid #FECACA;
                border-left: 4px solid #DC2626;
                border-radius: 8px;
                padding: 1.1rem 1.2rem;
                margin-bottom: 0.9rem;
            }

            .ood-title {
                font-size: 1.05rem;
                font-weight: 700;
                color: #991B1B;
                margin: 0.4rem 0 0.45rem 0;
            }

            .ood-reason {
                font-size: 0.9rem;
                color: #7F1D1D;
                line-height: 1.55;
                margin: 0;
            }

            .ood-explainer {
                background-color: var(--bg-surface);
                border: 1px solid var(--border-hairline);
                border-left: 3px solid var(--accent-sky);
                border-radius: 6px;
                padding: 0.8rem 1rem;
                font-size: 0.85rem;
                color: var(--text-secondary);
                line-height: 1.55;
            }

            .section-heading {
                font-size: 1.08rem;
                font-weight: 600;
                color: var(--text-primary);
                letter-spacing: -0.01em;
                margin: 0 0 0.2rem 0;
            }

            .section-caption {
                font-size: 0.84rem;
                color: var(--text-muted);
                margin: 0 0 0.85rem 0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading multimodal EfficientNetB4 inference engine...")
def load_predictor() -> DermatologyPredictor:
    """Load trained artifacts when available, falling back cleanly to Demo Mode."""
    return DermatologyPredictor(
        model_path=MODELS_DIR / BEST_MODEL_FILENAME,
        preprocessor_path=PROCESSED_DATA_DIR / PREPROCESSOR_FILENAME,
        allow_demo_fallback=True,
    )


def _render_probability_chart(probabilities: List[Dict[str, Any]]) -> plt.Figure:
    """Create a minimalist 7-class horizontal bar chart aligned with the UI palette."""
    ordered = list(reversed(probabilities))
    labels = [f"{item['code'].upper()}  ·  {item['name']}" for item in ordered]
    values = [item["probability"] * 100.0 for item in ordered]

    colors: List[str] = []
    for idx, item in enumerate(ordered):
        is_top = idx == len(ordered) - 1
        if is_top:
            _, _, accent = RISK_STYLES.get(item["risk_level"], ("#F0FDFA", "#0F766E", "#0F766E"))
            colors.append(accent)
        else:
            colors.append("#CBD5E1")

    fig, ax = plt.subplots(figsize=(9.2, 3.85), dpi=200)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")

    bars = ax.barh(labels, values, color=colors, height=0.56, edgecolor="none")

    max_val = max(values) if values else 100.0
    ax.set_xlim(0.0, max(100.0, max_val * 1.15))
    ax.set_xlabel("Predicted Probability (%)", fontsize=9.5, color="#475569", labelpad=8)

    # Remove chart junk while keeping a single crisp hairline baseline
    for spine_name in ("top", "right", "bottom"):
        ax.spines[spine_name].set_visible(False)
    ax.spines["left"].set_color("#E2E8F0")
    ax.spines["left"].set_linewidth(1.0)

    ax.xaxis.grid(True, linestyle="--", linewidth=0.75, alpha=0.75, color="#E2E8F0")
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8.8, colors="#64748B", length=0)
    ax.tick_params(axis="y", labelsize=9.2, colors="#475569", length=0, pad=8)

    # Emphasize the top predicted category label
    y_tick_labels = ax.get_yticklabels()
    if y_tick_labels:
        y_tick_labels[-1].set_color("#0F172A")
        y_tick_labels[-1].set_fontweight("semibold")

    for idx, (bar, val) in enumerate(zip(bars, values)):
        is_top = idx == len(ordered) - 1
        ax.text(
            val + 1.3,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if is_top else "medium",
            color="#0F172A" if is_top else "#475569",
        )

    fig.tight_layout(pad=0.8)
    return fig


def _render_empty_state() -> None:
    """Render an intentional 3-step onboarding workspace before an image is provided."""
    st.markdown(
        """
        <div class="fade-in-delay-1">
            <div class="onboarding-heading">Screening Workflow</div>
            <div class="onboarding-grid">
                <div class="step-item">
                    <div class="step-num">01</div>
                    <div class="step-title">Upload or Capture Lesion</div>
                    <div class="step-desc">
                        Upload a dermoscopic skin lesion image from the left sidebar or open
                        <strong>Capture Photo from Camera</strong> for direct acquisition.
                    </div>
                </div>
                <div class="step-item">
                    <div class="step-num">02</div>
                    <div class="step-title">Set Patient Context</div>
                    <div class="step-desc">
                        Provide patient age, biological sex, and anatomical site so visual
                        features fuse cleanly with clinical priors.
                    </div>
                </div>
                <div class="step-item">
                    <div class="step-num">03</div>
                    <div class="step-title">Review Triage &amp; Differentials</div>
                    <div class="step-desc">
                        Inspect the top predicted HAM10000 class, calibrated confidence bar,
                        risk indicator, and ranked 7-class differential distribution.
                    </div>
                </div>
            </div>
            <div class="guidelines-grid">
                <div>
                    <div class="guideline-label">Recommended Image Quality</div>
                    <div class="guideline-text">
                        Use a sharp, close-up dermoscopic or clinical skin lesion photo centered
                        under even, glare-free lighting.
                    </div>
                </div>
                <div>
                    <div class="guideline-label">Supported Inputs</div>
                    <div class="guideline-text">
                        Accepts JPG, JPEG, PNG uploads or live webcam capture; automatically
                        resized to 380&times;380 RGB for EfficientNetB4.
                    </div>
                </div>
                <div>
                    <div class="guideline-label">Out-of-Distribution Safety Gate</div>
                    <div class="guideline-text">
                        Non-skin photographs, documents, and screenshots are automatically
                        screened and rejected prior to reporting differentials.
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> Tuple[Optional[Image.Image], str, Optional[float], str, str]:
    """Render sidebar controls organized into Image Acquisition and Clinical Metadata."""
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">Patient &amp; Lesion Inputs</div>
        <div class="sidebar-subtitle">Configure visual and clinical inputs below.</div>
        <div class="sidebar-section-label">1. Lesion Image Acquisition</div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("camera_active", False)
    st.session_state.setdefault("camera_widget_nonce", 0)

    uploaded_file = st.sidebar.file_uploader(
        "Dermoscopic Lesion Image",
        type=["jpg", "jpeg", "png"],
        help="Upload a dermoscopic skin lesion image (resized internally to 380x380).",
    )

    camera_file = None
    if not st.session_state["camera_active"]:
        if st.sidebar.button("Capture Photo from Camera", use_container_width=True):
            st.session_state["camera_active"] = True
            st.rerun()
    else:
        camera_file = st.sidebar.camera_input(
            "Capture Lesion Photo",
            key=f"lesion_camera_input_{st.session_state['camera_widget_nonce']}",
            help="Center the skin lesion in clear, even lighting before capturing.",
        )
        col_clear, col_close = st.sidebar.columns(2)
        if col_clear.button("Clear / Retake", use_container_width=True):
            st.session_state["camera_widget_nonce"] += 1
            st.rerun()
        if col_close.button("Close Camera", use_container_width=True):
            st.session_state["camera_active"] = False
            st.session_state["camera_widget_nonce"] += 1
            st.rerun()

    # Precedence: active camera capture takes priority while camera mode is open
    active_image: Optional[Image.Image] = None
    image_source = ""
    if st.session_state["camera_active"] and camera_file is not None:
        active_image = Image.open(camera_file).convert("RGB")
        image_source = "Camera Capture"
        if uploaded_file is not None:
            st.sidebar.caption(
                "Using active camera capture. Close or clear the camera to analyze the uploaded file."
            )
    elif uploaded_file is not None:
        active_image = Image.open(uploaded_file).convert("RGB")
        image_source = f"Uploaded: {uploaded_file.name}"

    st.sidebar.markdown(
        """
        <div class="sidebar-divider"></div>
        <div class="sidebar-section-label">2. Clinical Metadata</div>
        """,
        unsafe_allow_html=True,
    )

    age_unknown = st.sidebar.checkbox("Patient age unknown", value=False)
    age_value: Optional[float]
    if age_unknown:
        age_value = None
        st.sidebar.caption("Missing age will be imputed using the training-set median.")
    else:
        age_value = float(
            st.sidebar.slider(
                "Age (years)",
                min_value=0,
                max_value=100,
                value=52,
                step=1,
            )
        )

    sex_value = st.sidebar.selectbox(
        "Biological Sex",
        options=list(SEX_OPTIONS),
        index=0,
        format_func=lambda s: s.capitalize(),
    )

    localization_value = st.sidebar.selectbox(
        "Anatomical Site",
        options=list(LOCALIZATION_OPTIONS),
        index=0,
        format_func=lambda loc: loc.title(),
    )

    st.sidebar.markdown(
        f"""
        <div class="sidebar-divider"></div>
        <div class="sidebar-spec-note">
            <strong>Model Input Spec</strong><br/>
            EfficientNetB4 <code>{IMG_SIZE[0]}x{IMG_SIZE[1]}</code> RGB + standardized
            clinical metadata vector.
        </div>
        """,
        unsafe_allow_html=True,
    )

    return active_image, image_source, age_value, sex_value, localization_value


def main() -> None:
    """Render the Streamlit preliminary dermatological diagnosis application."""
    st.set_page_config(
        page_title="DermaAI — Preliminary Lesion Screening",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    # Compact Header Bar
    st.markdown(
        """
        <div class="header-block fade-in">
            <div class="eyebrow-badge">DERMAAI &middot; MULTIMODAL CLINICAL SCREENING</div>
            <h1 class="app-title">Preliminary Dermatological Screening</h1>
            <p class="app-subtitle">
                EfficientNetB4 + Clinical Metadata Fusion &middot; HAM10000 7-Class Taxonomy
            </p>
        </div>
        <div class="disclaimer-strip fade-in">
            <strong>Clinical Disclaimer:</strong> AI-assisted research and preliminary screening
            prototype trained on HAM10000. This tool is <strong>not</strong> a certified medical
            device and must <strong>not</strong> replace in-person evaluation, dermoscopy, or
            biopsy by a board-certified dermatologist.
        </div>
        """,
        unsafe_allow_html=True,
    )

    predictor = load_predictor()

    if predictor.is_demo_mode:
        st.markdown(
            f"""
            <div class="demo-strip fade-in">
                <strong>Demo Mode Active:</strong> Trained artifacts
                (<code>models/{html.escape(BEST_MODEL_FILENAME)}</code> and
                <code>data/processed/{html.escape(PREPROCESSOR_FILENAME)}</code>) were not both
                found on disk. Predictions are generated by an uninitialized fallback model and
                are <strong>illustrative only</strong>. Run
                <code>python -m src.data_preprocessing</code> and
                <code>python -m src.train</code> to enable trained inference.
            </div>
            """,
            unsafe_allow_html=True,
        )

    active_image, image_source, age, sex, localization = _render_sidebar()

    st.markdown('<div class="section-hairline"></div>', unsafe_allow_html=True)

    if active_image is None:
        _render_empty_state()
        return

    with st.spinner("Running multimodal visual + clinical metadata inference..."):
        result = predictor.predict(
            image_input=active_image,
            age=age,
            sex=sex,
            localization=localization,
        )

    # ------------------------------------------------------------------
    # Side-by-Side Dermoscopic Input & Preliminary Assessment
    # ------------------------------------------------------------------
    left_col, right_col = st.columns([1.0, 1.35], gap="large")

    with left_col:
        st.markdown('<div class="panel-kicker fade-in">Dermoscopic Input</div>', unsafe_allow_html=True)
        st.image(active_image, use_container_width=True)
        age_display = "Unknown (imputed)" if age is None else f"{int(age)} yrs"
        st.markdown(
            f"""
            <div class="meta-strip fade-in-delay-1">
                <span><strong>Source:</strong> {html.escape(image_source)}</span>
                <span><strong>Age:</strong> {html.escape(age_display)}</span>
                <span><strong>Sex:</strong> {html.escape(sex.capitalize())}</span>
                <span><strong>Site:</strong> {html.escape(localization.title())}</span>
                <span><strong>Spec:</strong> {IMG_SIZE[0]}&times;{IMG_SIZE[1]} RGB</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown('<div class="panel-kicker fade-in">Preliminary Assessment</div>', unsafe_allow_html=True)

        if not result.get("is_valid_lesion", True):
            inv_bg, inv_text, inv_accent = RISK_STYLES["Invalid"]
            rejection_reason = html.escape(
                str(
                    result.get(
                        "rejection_reason",
                        "Please upload or capture a clear dermoscopic skin lesion image.",
                    )
                )
            )
            st.markdown(
                f"""
                <div class="fade-in-delay-1">
                    <div class="ood-panel">
                        <span class="risk-pill" style="background:{inv_bg}; color:{inv_text}; border:1px solid {inv_accent};">
                            <span class="risk-dot" style="background:{inv_accent};"></span>
                            Invalid Input
                        </span>
                        <div class="ood-title">Not Recognized as a Valid Skin Lesion Image</div>
                        <p class="ood-reason">{rejection_reason}</p>
                    </div>
                    <div class="ood-explainer">
                        <strong>Why was this blocked?</strong> DermaAI applies an Out-of-Distribution
                        (OOD) safety gate before reporting class probabilities to prevent closed-set
                        misclassification on documents, screenshots, or non-skin photographs.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        confidence_val = min(max(float(result["confidence"]), 0.0), 1.0)
        confidence_pct = confidence_val * 100.0
        risk_level = str(result["risk_level"])
        bg_color, text_color, accent_color = RISK_STYLES.get(
            risk_level, ("#F0FDFA", "#0F766E", "#0F766E")
        )

        st.markdown(
            f"""
            <div class="fade-in-delay-1">
                <div class="diagnosis-name">{html.escape(str(result['predicted_name']))}</div>
                <div class="diagnosis-code">HAM10000 Class Code &middot; {html.escape(str(result['predicted_code']).upper())}</div>
                <div class="kpi-row">
                    <div>
                        <div class="kpi-label">Model Confidence</div>
                        <div class="kpi-value">{confidence_pct:.1f}%</div>
                    </div>
                    <div style="text-align: right;">
                        <div class="kpi-label">Clinical Risk Triage</div>
                        <span class="risk-pill" style="background:{bg_color}; color:{text_color}; border:1px solid {accent_color};">
                            <span class="risk-dot" style="background:{accent_color};"></span>
                            {html.escape(risk_level)} Risk
                        </span>
                    </div>
                </div>
                <div class="confidence-track">
                    <div class="confidence-fill" style="width:{confidence_pct:.2f}%; background-color:{accent_color};"></div>
                </div>
                <div class="triage-strip" style="border-left-color:{accent_color};">
                    <div class="triage-strip-label">Preliminary Triage Guidance</div>
                    {html.escape(str(result['triage_guidance']))}
                </div>
                <div class="clinical-description-label">About This Lesion Category</div>
                <p class="clinical-description">{html.escape(str(result['description']))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # Ranked Probability Breakdown Across All 7 HAM10000 Categories
    # ------------------------------------------------------------------
    st.markdown(
        """
        <div class="section-hairline"></div>
        <div class="fade-in-delay-2">
            <div class="section-heading">Differential Probability Distribution</div>
            <div class="section-caption">
                Ranked softmax probabilities across all 7 HAM10000 diagnostic categories.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig = _render_probability_chart(result["probabilities"])
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with st.expander("View Detailed Probability Table"):
        table_df = pd.DataFrame(
            [
                {
                    "Code": item["code"].upper(),
                    "Clinical Diagnosis": item["name"],
                    "Risk Triage": item["risk_level"],
                    "Probability (%)": round(item["probability"] * 100.0, 2),
                }
                for item in result["probabilities"]
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
