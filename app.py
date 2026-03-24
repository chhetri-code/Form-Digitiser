import streamlit as st
import json
import os
from openai import OpenAI
from pipeline import run_stage1_ocr, run_stage2_reasoning
from utils import encode_image_to_base64, get_image_media_type

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Insurance Form OCR",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        color: #6b7280;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .stage-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 8px;
    }
    .stage1-badge { background: #dbeafe; color: #1d4ed8; }
    .stage2-badge { background: #d1fae5; color: #065f46; }
    .metric-card {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 4px 0;
    }
    .field-label {
        font-size: 0.75rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .field-value {
        font-size: 1rem;
        color: #111827;
        font-weight: 500;
    }
    .changed-field {
        background: #fef3c7;
        border-color: #f59e0b;
    }
    div[data-testid="stExpander"] {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=os.environ.get("OPENAI_API_KEY", ""),
        help="Your OpenAI API key. Never share this.",
    )
    
    st.divider()
    st.markdown("### 🧪 Demo Mode")
    use_mock = st.toggle(
        "Use mock email validator",
        value=True,
        help="In demo mode, jsmithl@gmail.com resolves as valid. Disable to use real regex validation.",
    )
    
    st.divider()
    st.markdown("### 📖 How it works")
    st.markdown("""
    **Stage 1 — GPT-4.1 Vision**  
    Extracts all visible text from the form image into structured fields. Flags ambiguous characters (e.g. `l` vs `1`).
    
    **Stage 2 — o4-mini Reasoning**  
    Validates and fills in missing fields using tool calling:
    - Validates email addresses
    - Looks up zip codes / counties via web search
    - Picks between ambiguous values
    """)
    
    st.divider()
    st.caption("Built with OpenAI GPT-4.1 + o4-mini · Streamlit")


# ─── Main App ─────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">📋 Insurance Form OCR Pipeline</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload a handwritten insurance form — AI extracts, validates, and structures the data automatically.</p>', unsafe_allow_html=True)

# File upload
uploaded_file = st.file_uploader(
    "Upload form image",
    type=["png", "jpg", "jpeg", "webp"],
    help="Upload a photo or scan of the insurance form.",
)

demo_col, _ = st.columns([1, 3])
with demo_col:
    use_demo_image = st.button("🖼️ Use demo image (from OpenAI cookbook)", use_container_width=True)

run_btn = st.button("🚀 Process Form", type="primary", use_container_width=False, disabled=not api_key)

if not api_key:
    st.warning("⚠️ Please enter your OpenAI API key in the sidebar to proceed.")

# ─── Process ──────────────────────────────────────────────────────────────────
if run_btn and api_key:
    if not uploaded_file and not use_demo_image:
        st.error("Please upload an image or click 'Use demo image'.")
        st.stop()

    client = OpenAI(api_key=api_key)

    # ── Stage 1 ──
    st.markdown("---")
    st.markdown('<span class="stage-badge stage1-badge">STAGE 1 · GPT-4.1 Vision OCR</span>', unsafe_allow_html=True)
    
    with st.spinner("Extracting text from form image..."):
        try:
            if use_demo_image and not uploaded_file:
                # Use the demo URL from the OpenAI cookbook
                import urllib.request
                url = "https://drive.usercontent.google.com/download?id=1-tZ526AW3mX1qthvgi8spaaxxeqFG5_6"
                
                # For demo: pass as URL directly via a temporary messages structure
                from models import InsuranceFormData
                import json as _json

                OCR_PROMPT_TEXT = """You are a helpful assistant who excels at processing insurance forms.
You will be given an image of a hand-filled insurance form. Your job is to OCR the data into the given structured format.
Fill out the fields as exactly as possible. If a written character could possibly be ambiguous (i.e. l or 1, o or 0), 
include all possibilities in the field separated by "OR", especially for email addresses."""

                messages = [
                    {"role": "system", "content": OCR_PROMPT_TEXT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Here is a photo of the form filled out by the user:"},
                            {
                                "type": "input_image",
                                "image_url": url,
                                "detail": "auto",
                            },
                        ],
                    },
                ]
                response = client.responses.parse(
                    model="gpt-4.1-2025-04-14",
                    input=messages,
                    text_format=InsuranceFormData,
                    temperature=0,
                )
                s1_result = _json.loads(response.output_parsed.model_dump_json())
                s1_json = _json.dumps(s1_result, indent=2)
            else:
                image_b64 = encode_image_to_base64(uploaded_file)
                media_type = get_image_media_type(uploaded_file)
                s1_result, s1_json = run_stage1_ocr(client, image_b64, media_type)

            st.success("Stage 1 complete — raw OCR extracted.")
        except Exception as e:
            st.error(f"Stage 1 failed: {e}")
            st.stop()

    with st.expander("📄 Stage 1 Raw OCR Output", expanded=False):
        st.json(s1_result)

    # ── Stage 2 ──
    st.markdown('<span class="stage-badge stage2-badge">STAGE 2 · o4-mini Reasoning + Tool Calling</span>', unsafe_allow_html=True)
    
    log_placeholder = st.empty()
    log_lines = []

    def log(msg):
        log_lines.append(msg)
        log_placeholder.markdown("\n\n".join(log_lines))

    with st.spinner("Reasoning model validating and enriching data..."):
        try:
            s2_result, reasoning = run_stage2_reasoning(
                client,
                s1_json,
                use_mock_email=use_mock,
                log_callback=log,
            )
            log_placeholder.empty()
            st.success("Stage 2 complete — data validated and enriched.")
        except Exception as e:
            st.error(f"Stage 2 failed: {e}")
            st.stop()

    # ── Results Display ──
    st.markdown("---")
    st.markdown("## ✅ Final Extracted Data")

    def find_changes(before: dict, after: dict, path="") -> set:
        changed = set()
        for k in after:
            full_key = f"{path}.{k}" if path else k
            if k not in before:
                changed.add(full_key)
            elif isinstance(after[k], dict):
                changed |= find_changes(before.get(k, {}), after[k], full_key)
            elif str(before.get(k, "")) != str(after.get(k, "")):
                changed.add(full_key)
        return changed

    changed_keys = find_changes(s1_result, s2_result)

    def render_section(title: str, data: dict, prefix: str = ""):
        st.markdown(f"#### {title}")
        cols = st.columns(3)
        items = [(k, v) for k, v in data.items() if not isinstance(v, dict)]
        for i, (k, v) in enumerate(items):
            full_key = f"{prefix}.{k}" if prefix else k
            is_changed = full_key in changed_keys
            card_class = "metric-card changed-field" if is_changed else "metric-card"
            label = k.replace("_", " ").title()
            display_val = str(v) if not isinstance(v, bool) else ("✅ Yes" if v else "❌ No")
            if is_changed:
                s1_val = s1_result
                for part in (prefix.split(".") if prefix else []):
                    s1_val = s1_val.get(part, {})
                old_val = str(s1_val.get(k, "")) if isinstance(s1_val, dict) else ""
                change_note = f"<br><small style='color:#b45309'>was: <em>{old_val or 'empty'}</em></small>"
            else:
                change_note = ""
            
            with cols[i % 3]:
                st.markdown(
                    f'<div class="{card_class}">'
                    f'<div class="field-label">{label}</div>'
                    f'<div class="field-value">{display_val}</div>'
                    f'{change_note}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # Applicant
    col1, col2 = st.columns(2)
    with col1:
        render_section("👤 Applicant", s2_result["applicant"], "applicant")
    with col2:
        render_section("👤 Co-Applicant", s2_result["co_applicant"], "co_applicant")

    col3, col4 = st.columns(2)
    with col3:
        render_section("📍 Risk Address", s2_result["risk_address"], "risk_address")
    with col4:
        render_section("📬 Mailing Address", s2_result["mailing_address_if_different_than_risk_address"], "mailing_address_if_different_than_risk_address")

    render_section("🏠 Dwelling Details", s2_result["dwelling_details"], "dwelling_details")

    st.markdown("#### 📅 Policy Info")
    pi_cols = st.columns(4)
    policy_fields = {
        "Participating Insurer": s2_result["participating_insurer"],
        "Policy Number": s2_result["companion_policy_number"],
        "Effective Date": s2_result["effective_date"],
        "Expiration Date": s2_result["expiration_date"],
    }
    for i, (label, val) in enumerate(policy_fields.items()):
        with pi_cols[i]:
            st.markdown(
                f'<div class="metric-card"><div class="field-label">{label}</div>'
                f'<div class="field-value">{val}</div></div>',
                unsafe_allow_html=True,
            )

    if changed_keys:
        st.info(f"🟡 **{len(changed_keys)} field(s)** were enriched or corrected by the reasoning model (highlighted above).")

    # Reasoning chain
    if reasoning:
        with st.expander("🧠 Model Reasoning Chain-of-Thought", expanded=False):
            for i, text in enumerate(reasoning):
                st.markdown(f"**Turn {i+1}**")
                st.markdown(text)
                if i < len(reasoning) - 1:
                    st.divider()

    # Raw JSON download
    st.markdown("---")
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            "⬇️ Download Final JSON",
            data=json.dumps(s2_result, indent=2),
            file_name="insurance_form_extracted.json",
            mime="application/json",
        )
    with col_dl2:
        st.download_button(
            "⬇️ Download Stage 1 JSON (raw OCR)",
            data=s1_json,
            file_name="insurance_form_ocr_raw.json",
            mime="application/json",
        )
