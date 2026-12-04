"""Interactive Streamlit Preliminary Diagnosis Tool for HAM10000 Dermatological Lesions.

Combines dermoscopic skin lesion imaging (EfficientNetB4 @ 380x380) with patient
clinical metadata (age, sex, anatomical site) through ``src.predict.DermatologyPredictor``.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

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

RISK_STYLES: Dict[str, Tuple[str, str, str]] = {
    # (badge_bg, badge_text, border_accent)
    "High": ("#FDECEA", "#B42318", "#D92D20"),
    "Moderate": ("#FEF4E6", "#B54708", "#F79009"),
    "Low": ("#ECFDF3", "#027A48", "#12B76A"),
}


def _inject_styles() -> None:
    """Apply clean, unboxed clinical typography and subtle accent styling."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2rem;
                padding-bottom: 3rem;
                max-width: 1180px;
            }
            .disclaimer-banner {
                border-left: 4px solid #B42318;
                background-color: #FEF3F2;
                color: #7A271A;
                padding: 0.9rem 1.15rem;
                border-radius: 4px;
                margin-bottom: 1.25rem;
                font-size: 0.94rem;
                line-height: 1.5;
            }
            .demo-banner {
                border-left: 4px solid #155EEF;
                background-color: #EFF4FF;
                color: #1849A9;
                padding: 0.85rem 1.15rem;
                border-radius: 4px;
                margin-bottom: 1.25rem;
                font-size: 0.92rem;
                line-height: 1.5;
            }
            .diagnosis-title {
                font-size: 1.65rem;
                font-weight: 700;
                margin-bottom: 0.25rem;
                line-height: 1.25;
            }
            .diagnosis-code {
                font-size: 0.9rem;
                color: #667085;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                margin-bottom: 0.75rem;
            }
            .risk-pill {
                display: inline-block;
                padding: 0.28rem 0.75rem;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.88rem;
                margin-top: 0.25rem;
                margin-bottom: 0.75rem;
            }
            .triage-note {
                border-left: 3px solid #D0D5DD;
                padding: 0.65rem 0.95rem;
                background-color: rgba(102, 112, 133, 0.06);
                border-radius: 3px;
                font-size: 0.93rem;
                line-height: 1.5;
                margin: 0.75rem 0 1rem 0;
            }
            .meta-caption {
                font-size: 0.88rem;
                color: #667085;
                margin-top: 0.35rem;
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
    """Create a clean horizontal bar chart of ranked 7-class probabilities."""
    # Reverse order so highest probability appears at the top of the horizontal bar chart
    ordered = list(reversed(probabilities))
    labels = [f"{item['code'].upper()}  —  {item['name']}" for item in ordered]
    values = [item["probability"] * 100.0 for item in ordered]

    colors: List[str] = []
    for idx, item in enumerate(ordered):
        is_top = idx == len(ordered) - 1
        if is_top:
            _, _, accent = RISK_STYLES.get(item["risk_level"], ("#EFF4FF", "#1849A9", "#155EEF"))
            colors.append(accent)
        else:
            colors.append("#CBD5E1")

    fig, ax = plt.subplots(figsize=(8.6, 4.0), dpi=180)
    bars = ax.barh(labels, values, color=colors, height=0.62, edgecolor="none")

    ax.set_xlim(0.0, max(100.0, max(values) * 1.18))
    ax.set_xlabel("Predicted Probability (%)", fontsize=10, color="#344054")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D0D5DD")
    ax.spines["bottom"].set_color("#D0D5DD")
    ax.xaxis.grid(True, linestyle="--", alpha=0.45, color="#98A2B3")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=9.5, colors="#1D2939")
    ax.tick_params(axis="x", labelsize=9, colors="#475467")

    for bar, val in zip(bars, values):
        ax.text(
            val + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="semibold",
            color="#1D2939",
        )

    fig.tight_layout()
    return fig


def _render_sidebar() -> Tuple[Optional[Image.Image], str, Optional[float], str, str]:
    """Render sidebar controls for image upload, camera capture, and patient metadata."""
    st.sidebar.header("Patient & Lesion Inputs")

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

    st.sidebar.divider()
    st.sidebar.subheader("Clinical Metadata")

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

    st.sidebar.divider()
    st.sidebar.caption(
        f"Model input spec: EfficientNetB4 `{IMG_SIZE[0]}x{IMG_SIZE[1]}` RGB + "
        "standardized clinical metadata."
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

    st.title("AI-Based Preliminary Diagnosis of Dermatological Manifestations")
    st.caption(
        "Multimodal EfficientNetB4 + Clinical Metadata Fusion trained on the HAM10000 "
        "dermoscopic taxonomy (7 pigmented skin lesion categories)."
    )

    # Prominent Medical Disclaimer Banner
    st.markdown(
        """
        <div class="disclaimer-banner">
            <strong>Clinical Disclaimer:</strong> This application is an AI-assisted research
            and preliminary screening prototype developed on the HAM10000 dataset. It is
            <strong>not</strong> a certified medical device and must <strong>not</strong> be
            used as a substitute for in-person evaluation, dermoscopy, or biopsy by a
            board-certified dermatologist.
        </div>
        """,
        unsafe_allow_html=True,
    )

    predictor = load_predictor()

    if predictor.is_demo_mode:
        st.markdown(
            f"""
            <div class="demo-banner">
                <strong>Demo Mode Active:</strong> Trained production artifacts
                (<code>models/{BEST_MODEL_FILENAME}</code> and
                <code>data/processed/{PREPROCESSOR_FILENAME}</code>) were not both found on
                disk. The app is running with an uninitialized fallback model so you can test
                the end-to-end multimodal workflow; predictions below are
                <strong>illustrative only</strong>. Train on HAM10000 via
                <code>python -m src.data_preprocessing</code> and
                <code>python -m src.train</code> to enable real inference.
            </div>
            """,
            unsafe_allow_html=True,
        )

    active_image, image_source, age, sex, localization = _render_sidebar()

    if active_image is None:
        st.info(
            "Upload a dermoscopic skin lesion image from the left sidebar—or click "
            "**Capture Photo from Camera**—to run a preliminary multimodal assessment."
        )
        return

    with st.spinner("Running multimodal visual + clinical metadata inference..."):
        result = predictor.predict(
            image_input=active_image,
            age=age,
            sex=sex,
            localization=localization,
        )

    # ------------------------------------------------------------------
    # Side-by-Side Image & Top Diagnosis Summary
    # ------------------------------------------------------------------
    left_col, right_col = st.columns([1.0, 1.35], gap="large")

    with left_col:
        st.subheader("Dermoscopic Input")
        st.image(active_image, use_container_width=True)
        age_display = "Unknown (imputed)" if age is None else f"{int(age)} yrs"
        st.markdown(
            f"<div class='meta-caption'>"
            f"<strong>Source:</strong> {image_source}<br/>"
            f"<strong>Metadata:</strong> Age: {age_display} &nbsp;|&nbsp; "
            f"Sex: {sex.capitalize()} &nbsp;|&nbsp; Site: {localization.title()}"
            f"</div>",
            unsafe_allow_html=True,
        )

    with right_col:
        st.subheader("Preliminary Assessment")

        if not result.get("is_valid_lesion", True):
            st.error(
                "**Input Rejected — Not Recognized as a Valid Skin Lesion Image**\n\n"
                f"{result.get('rejection_reason', 'Please upload a clear dermoscopic skin lesion image.')}"
            )
            st.info(
                "**Why was this blocked?** DermaAI includes an Out-of-Distribution (OOD) safety gate "
                "to prevent closed-set classification on documents, screenshots, or non-skin photographs."
            )
            return
        confidence_pct = result["confidence"] * 100.0
        risk_level = result["risk_level"]
        bg_color, text_color, border_color = RISK_STYLES.get(
            risk_level, ("#EFF4FF", "#1849A9", "#155EEF")
        )

        st.markdown(
            f"<div class='diagnosis-title'>{result['predicted_name']}</div>"
            f"<div class='diagnosis-code'>HAM10000 Class Code: {result['predicted_code'].upper()}</div>",
            unsafe_allow_html=True,
        )

        metric_col, risk_col = st.columns([1.0, 1.0])
        metric_col.metric(label="Model Confidence", value=f"{confidence_pct:.1f}%")
        risk_col.markdown(
            f"<div style='font-size:0.875rem; color:#667085;'>Clinical Risk Triage</div>"
            f"<span class='risk-pill' style='background:{bg_color}; color:{text_color}; "
            f"border:1px solid {border_color};'>{risk_level} Risk</span>",
            unsafe_allow_html=True,
        )

        st.progress(min(max(result["confidence"], 0.0), 1.0))

        st.markdown(
            f"<div class='triage-note' style='border-left-color:{border_color};'>"
            f"<strong>Preliminary Triage Guidance:</strong> {result['triage_guidance']}"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("**About This Lesion Category**")
        st.write(result["description"])

    # ------------------------------------------------------------------
    # Ranked Probability Breakdown Across All 7 HAM10000 Categories
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Probability Distribution Across All 7 HAM10000 Categories")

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
