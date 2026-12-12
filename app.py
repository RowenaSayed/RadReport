from datetime import datetime
from typing import Dict, List

import streamlit as st
from model_engine import run_study_analysis

st.set_page_config(
    page_title="RadReport | Chest X-Ray AI Platform",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLINICAL_EXPLANATIONS: Dict[str, dict] = {
    "cardiomegaly": {
        "term": "Cardiomegaly (Enlarged Cardiac Silhouette)",
        "meaning": "This indicates an enlarged cardiac silhouette on the chest radiograph compared to standard references, which may reflect a chronic condition, a transient shift, or projection factors.",
        "check_point": "Kindly review cardiac size and contours with a qualified physician to determine clinical significance.",
    },
    "airspace_opacity": {
        "term": "Airspace Opacity / Infiltrate",
        "meaning": "This refers to an area of increased density within the lung parenchyma that may be associated with inflammation, fluid, or localized changes.",
        "check_point": "Please correlate this observation with clinical symptoms and any prior imaging studies with your care team.",
    },
    "pleural_effusion": {
        "term": "Pleural Effusion",
        "meaning": "This denotes fluid accumulation in the pleural space between the lung lining and chest wall, often affecting costophrenic sharpness or lower lung fields.",
        "check_point": "A physician can evaluate the volume, distribution, and appropriate next steps.",
    },
    "atelectasis": {
        "term": "Atelectasis",
        "meaning": "This describes partial collapse or reduced aeration of lung tissue, which may be focal or related to shallow inspiration during acquisition.",
        "check_point": "Please discuss whether this finding is localized or accompanied by respiratory symptoms.",
    },
    "low_lung_volumes": {
        "term": "Low Lung Volumes",
        "meaning": "This indicates that lung expansion appears somewhat reduced on the image, frequently linked to suboptimal inspiratory effort during the scan.",
        "check_point": "Consider reviewing inspiratory effort and full report context with your clinician.",
    },
    "granuloma": {
        "term": "Granuloma",
        "meaning": "This refers to a small, well-defined focus in the lung that often represents a benign or calcified remnant from a prior immune response.",
        "check_point": "Comparing with prior chest radiographs helps confirm long-term stability.",
    },
    "spine_degen": {
        "term": "Thoracic Spine Degenerative Changes",
        "meaning": "These are common age- or wear-related structural changes along the thoracic spine visible in the background of the radiograph.",
        "check_point": "Please interpret these changes alongside your age and any back or chest symptoms.",
    },
    "normal_acute": {
        "term": "No Acute Cardiopulmonary Abnormality",
        "meaning": "This indicates that no prominent acute cardiopulmonary findings were identified within the current model thresholds.",
        "check_point": "Please remain guided by your physician, particularly if you experience persistent or concerning symptoms.",
    },
}


def init_state() -> None:
    defaults = {
        "disclaimer_accepted": False,
        "step": "welcome",  # welcome -> role -> upload -> result
        "user_role": None,  # "doctor" | "patient"
        "comfort_mode": False,
        "has_lateral": "No",
        "analysis_result": None,
        "four_panel_focus": False,
        "print_mode": None,  # None | "report" | "images"
        "chatbot_open": False,
        "chatbot_mode": "report",  # "report" | "heatmap"
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def inject_modern_styles(comfort: bool) -> None:
    if comfort:
        bg_grad = "linear-gradient(135deg, #f4f1ea 0%, #ebe5d8 50%, #e4ddd0 100%)"
        glass_bg = "rgba(255, 252, 245, 0.84)"
        card_bg = "rgba(255, 253, 248, 0.92)"
        text_main = "#1f2933"
        text_muted = "#52606d"
        accent = "#1f6f68"
        border_col = "rgba(31, 41, 51, 0.14)"
    else:
        bg_grad = (
            "radial-gradient(circle at 12% 15%, rgba(20, 184, 166, 0.14), transparent 36%), "
            "radial-gradient(circle at 88% 10%, rgba(56, 189, 248, 0.14), transparent 38%), "
            "linear-gradient(160deg, #f7fafc 0%, #eef4f8 55%, #e8eff6 100%)"
        )
        glass_bg = "rgba(255, 255, 255, 0.72)"
        card_bg = "rgba(255, 255, 255, 0.86)"
        text_main = "#0f172a"
        text_muted = "#475569"
        accent = "#0d9488"
        border_col = "rgba(15, 23, 42, 0.10)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            color: {text_main};
        }}

        .stApp {{
            background: {bg_grad};
            min-height: 100vh;
        }}

        .floating-glass {{
            background: {glass_bg};
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid {border_col};
            border-radius: 22px;
            padding: 24px;
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.08), 0 2px 8px rgba(13, 148, 136, 0.05);
            transition: transform 0.25s ease, box-shadow 0.25s ease;
            margin-bottom: 18px;
        }}

        .floating-glass:hover {{
            transform: translateY(-2px);
            box-shadow: 0 24px 55px rgba(15, 23, 42, 0.11), 0 4px 12px rgba(13, 148, 136, 0.08);
        }}

        .medical-sheet {{
            position: relative;
            overflow: hidden;
            background: {card_bg};
            backdrop-filter: blur(12px);
            border: 1px solid {border_col};
            border-radius: 24px;
            padding: 28px;
            box-shadow: 0 20px 50px rgba(15, 23, 42, 0.09);
        }}

        .report-watermark {{
            position: absolute;
            top: 44%;
            left: 50%;
            transform: translate(-50%, -50%) rotate(-18deg);
            font-size: 56px;
            font-weight: 800;
            letter-spacing: 6px;
            color: rgba(13, 148, 136, 0.065);
            pointer-events: none;
            user-select: none;
            white-space: nowrap;
            z-index: 0;
        }}

        .report-content-layer {{
            position: relative;
            z-index: 1;
        }}

        .brand-logo-box {{
            display: inline-flex;
            align-items: center;
            gap: 10px;
            background: linear-gradient(135deg, {accent}, #0284c7);
            color: #ffffff;
            padding: 10px 18px;
            border-radius: 16px;
            font-weight: 800;
            font-size: 18px;
            box-shadow: 0 10px 24px rgba(13, 148, 136, 0.24);
        }}

        .status-pill-stable {{
            background: rgba(16, 185, 129, 0.14);
            color: #065f46;
            border: 1px solid rgba(16, 185, 129, 0.35);
            padding: 10px 20px;
            border-radius: 999px;
            font-weight: 700;
            display: inline-block;
            text-align: center;
        }}

        .status-pill-review {{
            background: rgba(245, 158, 11, 0.16);
            color: #92400e;
            border: 1px solid rgba(245, 158, 11, 0.40);
            padding: 10px 20px;
            border-radius: 999px;
            font-weight: 700;
            display: inline-block;
            text-align: center;
        }}

        .section-box {{
            background: rgba(255, 255, 255, 0.65);
            border: 1px solid {border_col};
            border-left: 4px solid {accent};
            border-radius: 16px;
            padding: 16px 18px;
            margin: 12px 0;
        }}

        .watchlist-box {{
            background: rgba(245, 158, 11, 0.09);
            border: 1px solid rgba(245, 158, 11, 0.32);
            border-left: 4px solid #d97706;
            border-radius: 16px;
            padding: 16px 18px;
            margin: 12px 0;
        }}

        .dimmed-report {{
            opacity: 0.18;
            filter: blur(1.5px);
            pointer-events: none;
            transition: opacity 0.25s ease;
        }}

        .muted-note {{
            color: {text_muted};
            font-size: 14px;
        }}

        .stButton > button {{
            border-radius: 14px;
            font-weight: 700;
            padding: 0.55rem 1.2rem;
            border: 1px solid {border_col};
            transition: all 0.2s ease;
        }}

        .stButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.10);
        }}

        @media print {{
            [data-testid="stSidebar"],
            [data-testid="stHeader"],
            .no-print {{
                display: none !important;
            }}
            .stApp {{
                background: #ffffff !important;
            }}
            .floating-glass, .medical-sheet {{
                box-shadow: none !important;
                border: 1px solid #cbd5e1 !important;
                backdrop-filter: none !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-logo-box" style="width:100%; justify-content:center; margin-bottom:14px;">
                🩺 RadReport AI
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.session_state.comfort_mode = st.toggle(
            "☀️ Comfort Reading Mode",
            value=st.session_state.comfort_mode,
        )
        st.markdown(
            """
            <div class="floating-glass" style="padding:14px; margin-top:12px;">
                <div style="font-weight:700; margin-bottom:6px;">🔒 Image Privacy Notice</div>
                <div class="muted-note">
                    Your uploaded radiographs are processed solely within your active session for analysis, display, and printing, and are never published publicly.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.disclaimer_accepted:
            st.markdown("---")
            st.caption("Platform Navigation:")
            if st.button("🏠 Welcome & Overview", use_container_width=True):
                st.session_state.step = "welcome"
                st.session_state.print_mode = None
                st.rerun()
            if st.button("👤 Role Selection", use_container_width=True):
                st.session_state.step = "role"
                st.session_state.print_mode = None
                st.rerun()
            if st.button("📤 Upload Radiographs", use_container_width=True):
                st.session_state.step = "upload"
                st.session_state.print_mode = None
                st.rerun()
            if st.session_state.analysis_result is not None:
                if st.button("📄 Report & Visuals", use_container_width=True):
                    st.session_state.step = "result"
                    st.session_state.print_mode = None
                    st.rerun()


def render_disclaimer_gate() -> None:
    st.markdown("<br>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2.2, 1])
    with mid:
        st.markdown(
            """
            <div class="floating-glass">
                <div class="brand-logo-box" style="margin-bottom:14px;">🩺 RadReport AI</div>
                <h2 style="margin:0 0 10px 0;">AI Notice & Acknowledgment</h2>
                <p class="muted-note" style="line-height:1.8;">
                    Welcome to <strong>RadReport</strong>. This platform uses <strong>Artificial Intelligence (AI)</strong> to assist in reviewing chest radiographs, drafting structured report summaries, and generating visual attention heatmaps.
                    <br><br>
                    <strong>Please Note:</strong> All AI-generated outputs and reports are <strong>informational and non-certified for standalone clinical diagnosis</strong>, and do not replace evaluation by a qualified physician.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        checked = st.checkbox(
            "I acknowledge that this platform is powered by AI, its reports are not medically certified for standalone diagnosis, and a qualified physician should review all findings.",
            value=False,
        )
        if st.button("Agree and Continue", type="primary", disabled=not checked, use_container_width=True):
            st.session_state.disclaimer_accepted = True
            st.session_state.step = "welcome"
            st.rerun()


def render_welcome_step() -> None:
    st.markdown(
        """
        <div class="floating-glass">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <span class="brand-logo-box">🩺 RadReport</span>
                    <h1 style="margin:14px 0 6px 0; font-size:32px;">Welcome to the RadReport Platform</h1>
                    <p class="muted-note" style="font-size:16px; margin:0;">
                        A modern chest X-ray decision-support workspace combining structured reporting, clinical review flags, and visual attention heatmaps.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="floating-glass">
                <h3>📝 Structured Reporting</h3>
                <p class="muted-note">
                    Generates organized chest radiograph summaries covering FINDINGS, Watchlist observations, and IMPRESSION to support clear review.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="floating-glass">
                <h3>🔥 Grad-CAM Heatmaps</h3>
                <p class="muted-note">
                    Highlights key regions attended by the vision model alongside your uploaded radiographs for transparent visual inspection.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="floating-glass">
                <h3>💬 Report Assistant</h3>
                <p class="muted-note">
                    Explains terms appearing in your generated report in plain language and guides you through interpreting the heatmaps.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.button("Continue to Role Selection →", type="primary", use_container_width=True):
        st.session_state.step = "role"
        st.rerun()


def render_role_step() -> None:
    st.markdown(
        """
        <div class="floating-glass">
            <h2 style="margin:0 0 6px 0;">Please Select Your Role</h2>
            <p class="muted-note" style="margin:0;">
                We tailor post-report guidance gently based on whether you are reviewing as a clinician or as a patient.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_doc, col_pat = st.columns(2)
    with col_doc:
        st.markdown(
            """
            <div class="floating-glass">
                <h3>👨‍⚕️ Doctor / Clinician</h3>
                <p class="muted-note">
                    Direct access to the structured report, clinical review indicators, side-by-side heatmaps, focused image view, and print tools.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Continue as Doctor", type="primary", use_container_width=True):
            st.session_state.user_role = "doctor"
            st.session_state.step = "upload"
            st.rerun()

    with col_pat:
        st.markdown(
            """
            <div class="floating-glass">
                <h3>🙋‍♂️ Patient</h3>
                <p class="muted-note">
                    Includes clear, supportive guidance after the report indicating whether prompt medical review is advisable, along with plain-language explanations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Continue as Patient", type="primary", use_container_width=True):
            st.session_state.user_role = "patient"
            st.session_state.step = "upload"
            st.rerun()


def render_upload_step() -> None:
    role_label = "Doctor" if st.session_state.user_role == "doctor" else "Patient"
    st.markdown(
        f"""
        <div class="floating-glass">
            <h2 style="margin:0 0 6px 0;">Upload Chest Radiographs — Role: {role_label}</h2>
            <p class="muted-note" style="margin:0;">
                Please upload the frontal chest X-ray and indicate whether a lateral view is also available.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown('<div class="floating-glass">', unsafe_allow_html=True)
        st.markdown("### 1. Frontal Chest X-Ray")
        frontal_file = st.file_uploader(
            "Select Frontal Radiograph (PNG / JPG / JPEG)",
            type=["png", "jpg", "jpeg"],
            key="frontal_uploader",
        )
        if frontal_file is not None:
            st.image(frontal_file, caption="Frontal X-Ray Preview", use_container_width=True)

        st.markdown("### 2. Is a Lateral Radiograph Available?")
        has_lateral = st.radio(
            "Do you have a lateral view to include?",
            options=["No", "Yes"],
            index=0 if st.session_state.has_lateral == "No" else 1,
            horizontal=True,
        )
        st.session_state.has_lateral = has_lateral

        lateral_file = None
        if has_lateral == "Yes":
            lateral_file = st.file_uploader(
                "Select Lateral Radiograph (PNG / JPG / JPEG)",
                type=["png", "jpg", "jpeg"],
                key="lateral_uploader",
            )
            if lateral_file is not None:
                st.image(lateral_file, caption="Lateral X-Ray Preview", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown(
            """
            <div class="floating-glass">
                <h3>🛡️ Image Privacy & Handling</h3>
                <p class="muted-note" style="line-height:1.8;">
                    • Images are handled within your active session to generate the report, heatmaps, and printable views.<br>
                    • Uploaded images are not published publicly.<br>
                    • Selecting "No" for a lateral view proceeds smoothly using the frontal radiograph.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    can_analyze = frontal_file is not None and (has_lateral == "No" or lateral_file is not None)
    if st.button("🔍 Analyze Radiograph & Generate Report", type="primary", disabled=not can_analyze, use_container_width=True):
        with st.spinner("Analyzing radiograph, composing report, and generating Grad-CAM heatmaps..."):
            res = run_study_analysis(
                frontal_file=frontal_file,
                lateral_file=lateral_file if has_lateral == "Yes" else None,
                artifacts_dir="radreport_v4_artifacts",
            )
            st.session_state.analysis_result = res
            st.session_state.four_panel_focus = False
            st.session_state.print_mode = None
            st.session_state.chatbot_open = False
            st.session_state.step = "result"
            st.rerun()


def _build_plain_report_text(res: dict, role_label: str) -> str:
    watchlist_txt = ", ".join(res["watchlist_items"]) if res["watchlist_items"] else "No additional watchlist observations."
    status_txt = "Clinical Review Recommended (Needs Review)" if res["needs_review"] else "Stable / No Acute Findings Flagged"
    return (
        "========================================\n"
        "RadReport — Chest Radiograph Report\n"
        "========================================\n"
        f"Role: {role_label}\n"
        f"Report Status: {status_txt}\n"
        f"Processing Time: {res['elapsed_sec']}s\n\n"
        "[IMPRESSION]\n"
        f"{res['impression']}\n\n"
        "[FINDINGS]\n"
        f"{res['findings']}\n\n"
        "[WATCHLIST / SUSPECTED OBSERVATIONS]\n"
        f"{watchlist_txt}\n\n"
        "Disclaimer: Generated by AI for informational support; not a certified medical diagnosis.\n"
    )


def _extract_report_explanations(res: dict) -> List[dict]:
    combined = f"{res['impression']} {res['findings']} {' '.join(res['watchlist_items'])}".lower()
    matched: List[dict] = []

    keyword_map = {
        "cardiomegaly": ["cardiomegaly", "heart is enlarged", "enlarged heart"],
        "airspace_opacity": ["opacity", "infiltrate", "consolidation"],
        "pleural_effusion": ["effusion", "pleural"],
        "atelectasis": ["atelectasis"],
        "low_lung_volumes": ["low lung volumes", "hypoinflated"],
        "granuloma": ["granuloma"],
        "spine_degen": ["spine", "degenerative"],
        "normal_acute": ["no acute", "clear", "normal limits"],
    }

    for key, phrases in keyword_map.items():
        if any(p in combined for p in phrases):
            matched.append(CLINICAL_EXPLANATIONS[key])

    if not matched:
        matched.append(CLINICAL_EXPLANATIONS["normal_acute"])
    return matched


def render_chatbot_panel(res: dict) -> None:
    st.markdown('<div class="floating-glass">', unsafe_allow_html=True)
    st.markdown("### 💬 RadReport Assistant — Report & Heatmap Guide")

    mode_col1, mode_col2, close_col = st.columns([1.4, 1.4, 0.8])
    with mode_col1:
        if st.button("📋 Explain Current Report", use_container_width=True):
            st.session_state.chatbot_mode = "report"
            st.rerun()
    with mode_col2:
        if st.button("🔥 Understand Heatmap with X-Ray", use_container_width=True):
            st.session_state.chatbot_mode = "heatmap"
            st.rerun()
    with close_col:
        if st.button("Close Assistant", use_container_width=True):
            st.session_state.chatbot_open = False
            st.rerun()

    if st.session_state.chatbot_mode == "report":
        st.markdown("#### What the Terms in Your Report Mean")
        explanations = _extract_report_explanations(res)
        for item in explanations:
            st.markdown(
                f"""
                <div class="section-box">
                    <div style="font-weight:800; margin-bottom:4px;">• {item['term']}</div>
                    <div style="margin-bottom:4px;"><strong>Plain Meaning:</strong> {item['meaning']}</div>
                    <div class="muted-note"><strong>Review Note:</strong> {item['check_point']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        quick_q = st.selectbox(
            "Choose a report question:",
            options=[
                "How is this report structured?",
                "What is the difference between FINDINGS and IMPRESSION?",
                "What does Watchlist mean?",
            ],
            index=0,
        )
        answers = {
            "How is this report structured?": "The report starts with a brief radiograph overview, followed by FINDINGS (detailed observations), Watchlist (optional items for closer attention), and IMPRESSION (the concise summary).",
            "What is the difference between FINDINGS and IMPRESSION?": "FINDINGS describes individual anatomical and radiographic details, while IMPRESSION provides a concise summary to help readers grasp the main takeaway quickly.",
            "What does Watchlist mean?": "Watchlist highlights moderate or borderline observations worth keeping in mind so a clinician can review them carefully alongside the full image.",
        }
        st.info(answers[quick_q])

    else:
        st.markdown("#### Reading the Grad-CAM Heatmap Alongside Your X-Ray")
        st.markdown(
            """
            <div class="section-box">
                <div><strong>How to Interpret:</strong> Warmer or more prominent regions indicate areas that received stronger visual attention from the model, while the original radiograph is shown beside it to verify anatomical context directly.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.image(res["frontal_pil"], caption="Frontal X-Ray (Original)", use_container_width=True)
        with c2:
            st.image(res["frontal_heatmap"], caption="Frontal Grad-CAM Heatmap", use_container_width=True)
        if res["lateral_pil"] is not None and res["lateral_heatmap"] is not None:
            c3, c4 = st.columns(2)
            with c3:
                st.image(res["lateral_pil"], caption="Lateral X-Ray (Original)", use_container_width=True)
            with c4:
                st.image(res["lateral_heatmap"], caption="Lateral Grad-CAM Heatmap", use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_print_images_sheet(res: dict) -> None:
    st.markdown(
        """
        <div class="medical-sheet">
            <div class="report-watermark">RadReport</div>
            <div class="report-content-layer">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:18px;">
                    <div style="font-weight:800; font-size:20px;">🖨️ Printable Radiograph & Grad-CAM Sheet</div>
                    <div class="brand-logo-box">🩺 RadReport</div>
                </div>
        """,
        unsafe_allow_html=True,
    )

    row1_l, row1_r = st.columns(2)
    with row1_l:
        st.image(res["frontal_pil"], caption="Frontal X-Ray", use_container_width=True)
    with row1_r:
        st.image(res["frontal_heatmap"], caption="Frontal Grad-CAM", use_container_width=True)

    if res["lateral_pil"] is not None and res["lateral_heatmap"] is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        row2_l, row2_r = st.columns(2)
        with row2_l:
            st.image(res["lateral_pil"], caption="Lateral X-Ray", use_container_width=True)
        with row2_r:
            st.image(res["lateral_heatmap"], caption="Lateral Grad-CAM", use_container_width=True)

    st.markdown("</div></div>", unsafe_allow_html=True)

    no_print_cols = st.columns([1, 1])
    with no_print_cols[0]:
        st.markdown('<div class="no-print">', unsafe_allow_html=True)
        if st.button("🖨️ Print This Page", type="primary", use_container_width=True):
            st.components.v1.html("<script>window.print();</script>", height=0)
        st.markdown("</div>", unsafe_allow_html=True)
    with no_print_cols[1]:
        st.markdown('<div class="no-print">', unsafe_allow_html=True)
        if st.button("↩️ Back to Results", use_container_width=True):
            st.session_state.print_mode = None
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


def render_result_step() -> None:
    res = st.session_state.analysis_result
    if res is None:
        st.session_state.step = "upload"
        st.rerun()
        return

    if st.session_state.print_mode == "images":
        render_print_images_sheet(res)
        return

    role_label = "Doctor" if st.session_state.user_role == "doctor" else "Patient"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    st.markdown('<div class="floating-glass no-print" style="padding:16px 22px;">', unsafe_allow_html=True)
    t1, t2, t3, t4 = st.columns([1.2, 1.4, 1.4, 1.1])
    with t1:
        if st.button("🖨️ Print Report", use_container_width=True):
            st.session_state.print_mode = "report"
            st.components.v1.html("<script>window.print();</script>", height=0)
            st.rerun()
    with t2:
        if st.button("🖼️ Print X-Rays & Heatmaps", use_container_width=True):
            st.session_state.print_mode = "images"
            st.rerun()
    with t3:
        focus_label = "↩️ Restore Full Report View" if st.session_state.four_panel_focus else "🔍 Compare Images Side-by-Side"
        if st.button(focus_label, use_container_width=True):
            st.session_state.four_panel_focus = not st.session_state.four_panel_focus
            st.rerun()
    with t4:
        st.download_button(
            label="⬇️ Download TXT",
            data=_build_plain_report_text(res, role_label),
            file_name="radreport_study.txt",
            mime="text/plain",
            use_container_width=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.four_panel_focus:
        st.markdown('<div class="floating-glass">', unsafe_allow_html=True)
        st.markdown("### 🖼️ Side-by-Side Radiographs & Grad-CAM Heatmaps")
        p1, p2 = st.columns(2)
        with p1:
            st.image(res["frontal_pil"], caption="Frontal X-Ray", use_container_width=True)
        with p2:
            st.image(res["frontal_heatmap"], caption="Frontal Grad-CAM", use_container_width=True)

        if res["lateral_pil"] is not None and res["lateral_heatmap"] is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            p3, p4 = st.columns(2)
            with p3:
                st.image(res["lateral_pil"], caption="Lateral X-Ray", use_container_width=True)
            with p4:
                st.image(res["lateral_heatmap"], caption="Lateral Grad-CAM", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    img_col, rep_col = st.columns([1.05, 1.35])

    with img_col:
        st.markdown('<div class="floating-glass">', unsafe_allow_html=True)
        st.markdown("### 🩻 Radiographs & Grad-CAM")
        st.caption("Select an option below to expand and compare the radiographs side by side.")

        f_left, f_right = st.columns(2)
        with f_left:
            st.image(res["frontal_pil"], caption="Frontal X-Ray", use_container_width=True)
        with f_right:
            st.image(res["frontal_heatmap"], caption="Frontal Grad-CAM", use_container_width=True)

        if st.button("🔍 View Side-by-Side", key="zoom_front_btn", use_container_width=True):
            st.session_state.four_panel_focus = not st.session_state.four_panel_focus
            st.rerun()

        if res["lateral_pil"] is not None and res["lateral_heatmap"] is not None:
            st.markdown("<hr style='opacity:0.25;'>", unsafe_allow_html=True)
            l_left, l_right = st.columns(2)
            with l_left:
                st.image(res["lateral_pil"], caption="Lateral X-Ray", use_container_width=True)
            with l_right:
                st.image(res["lateral_heatmap"], caption="Lateral Grad-CAM", use_container_width=True)

            if st.button("🔍 View All Four Side-by-Side", key="zoom_lat_btn", use_container_width=True):
                st.session_state.four_panel_focus = not st.session_state.four_panel_focus
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with rep_col:
        dim_class = "dimmed-report" if st.session_state.four_panel_focus else ""
        status_badge_html = (
            '<div class="status-pill-review">⚠️ Clinical Review Recommended (Needs Review)</div>'
            if res["needs_review"]
            else '<div class="status-pill-stable">✅ Stable / No Acute Findings Flagged</div>'
        )
        watchlist_html = (
            "<br>".join([f"• {w}" for w in res["watchlist_items"]])
            if res["watchlist_items"]
            else "No additional suspected or watchlist items flagged."
        )

        st.markdown(
            f"""
            <div class="medical-sheet {dim_class}">
                <div class="report-watermark">RadReport</div>
                <div class="report-content-layer">
                    <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:12px;">
                        <div>
                            <div style="font-size:21px; font-weight:800;">Chest Radiograph Report — RadReport</div>
                            <div class="muted-note">Generated: {now_str} | Role: {role_label} | Elapsed: {res['elapsed_sec']}s</div>
                        </div>
                        <div class="brand-logo-box">🩺 RadReport</div>
                    </div>

                    <div style="text-align:center; margin:16px 0;">
                        {status_badge_html}
                    </div>

                    <p style="font-weight:600; margin:10px 0 14px 0;">
                        Radiograph Overview: Automated chest X-ray assessment supported by vision modeling and Grad-CAM attention mapping.
                    </p>

                    <div class="section-box">
                        <div style="font-weight:800; margin-bottom:6px;">FINDINGS</div>
                        <div>{res['findings']}</div>
                    </div>

                    <div class="watchlist-box">
                        <div style="font-weight:800; margin-bottom:6px;">SUSPECTED FINDINGS / WATCHLIST</div>
                        <div>{watchlist_html}</div>
                    </div>

                    <div class="section-box" style="border-left-color:#0284c7;">
                        <div style="font-weight:800; margin-bottom:6px;">IMPRESSION</div>
                        <div style="font-size:17px; font-weight:700;">{res['impression']}</div>
                    </div>

                    <div class="muted-note" style="margin-top:14px; padding-top:10px; border-top:1px dashed rgba(100,116,139,0.35);">
                        Notice: This report is generated by an AI system for informational support and does not constitute a certified medical diagnosis.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.user_role == "patient" and not st.session_state.four_panel_focus:
            if res["needs_review"]:
                st.warning(
                    "**Guidance for Patient:** Based on the observations and watchlist notes in this report, we kindly recommend scheduling a prompt visit with a qualified physician to review your images and clinical picture. If you experience shortness of breath or chest discomfort, please seek medical care right away."
                )
            else:
                st.success(
                    "**Guidance for Patient:** No prominent acute findings were flagged in this initial pass. Even so, please share this report with your healthcare provider and seek prompt care if you have any symptoms of concern."
                )

        if not st.session_state.four_panel_focus:
            st.markdown('<div class="no-print" style="margin-top:12px;">', unsafe_allow_html=True)
            if st.button(
                "💬 Learn What This Report Means with RadReport Assistant",
                type="primary",
                use_container_width=True,
            ):
                st.session_state.chatbot_open = True
                st.session_state.chatbot_mode = "report"
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.chatbot_open:
        st.markdown("<br>", unsafe_allow_html=True)
        render_chatbot_panel(res)


def main() -> None:
    init_state()
    inject_modern_styles(comfort=st.session_state.comfort_mode)
    render_sidebar()

    if not st.session_state.disclaimer_accepted:
        render_disclaimer_gate()
        return

    step = st.session_state.step
    if step == "welcome":
        render_welcome_step()
    elif step == "role":
        render_role_step()
    elif step == "upload":
        render_upload_step()
    elif step == "result":
        render_result_step()


if __name__ == "__main__":
    main()