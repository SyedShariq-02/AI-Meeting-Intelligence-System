"""
TEYZIX CORE — Meeting Intelligence System
Main Streamlit Application (OpenRouter edition)
"""

import streamlit as st
import os
import time
from pathlib import Path

from modules.transcriber import transcribe_audio
from modules.diarizer import diarize_speakers
from modules.llm_processor import MeetingProcessor
from modules.exporter import export_markdown
from modules.utils import save_uploaded_file, extract_audio_from_video, get_file_info

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TEYZIX CORE — Meeting Intelligence",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    .main-header h1 { font-size: 2.5rem; margin: 0; font-weight: 700; }
    .main-header p  { font-size: 1.1rem; opacity: 0.85; margin-top: 0.5rem; }

    .card {
        background: #1e1e2e;
        border: 1px solid #30305a;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .stat-box {
        background: #0f3460;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .stat-box h3 { font-size: 2rem; margin: 0; color: #e94560; }
    .stat-box p  { margin: 0; opacity: 0.8; font-size: 0.9rem; }

    .action-item {
        background: #16213e;
        border-left: 4px solid #e94560;
        border-radius: 0 8px 8px 0;
        padding: 1rem;
        margin-bottom: 0.75rem;
    }
    .speaker-badge {
        display: inline-block;
        background: #0f3460;
        color: #e0e0e0;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.8rem;
        margin-right: 6px;
    }
    .success-banner {
        background: linear-gradient(90deg, #1a472a, #2d6a4f);
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #40916c;
    }
    .api-note {
        background: #1a2744;
        border: 1px solid #2a4a8a;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.85rem;
        margin-top: 0.5rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #e94560, #0f3460);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        transition: 0.2s;
    }
    .stButton > button:hover { opacity: 0.9; transform: translateY(-1px); }
    div[data-testid="stExpander"] { border: 1px solid #30305a; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ─── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🎙️ TEYZIX CORE</h1>
    <p>AI-Powered Meeting Intelligence System · Transcribe · Analyse · Act</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    # ── OpenRouter API Key ──────────────────────────────────────────────────────
    st.markdown("### 🔑 OpenRouter API")
    openrouter_key = st.text_input(
        "API Key",
        type="password",
        placeholder="sk-or-v1-...",
        help="Get your free key at https://openrouter.ai/keys",
    )
    st.markdown(
        '<div class="api-note">🔗 Get a free key at '
        '<a href="https://openrouter.ai/keys" target="_blank">openrouter.ai/keys</a></div>',
        unsafe_allow_html=True,
    )

    st.markdown("")

    # ── Model picker ────────────────────────────────────────────────────────────
    openrouter_model = st.selectbox(
        "🤖 LLM Model",
        options=[
            "openrouter/free",
            "mistralai/mistral-small-3.1-24b-instruct:free",
            "meta-llama/llama-3.3-70b-instruct:free",
            "google/gemma-3-12b-it:free",
            "google/gemma-3-27b-it:free",
            "deepseek/deepseek-r1:free",
            "qwen/qwen3-8b:free",
            "microsoft/phi-4-reasoning:free",
        ],
        index=0,
        help=(
            "'openrouter/free' auto-picks the best available free model. "
            "Use it as fallback if a specific model gives a 404."
        ),
    )
    st.markdown(
        '<div class="api-note">💡 If a model gives a 404, select '
        '<b>openrouter/free</b> — it always works.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── Whisper ─────────────────────────────────────────────────────────────────
    st.markdown("### 🎙️ Transcription")
    whisper_model = st.selectbox(
        "Whisper Model",
        ["tiny", "base", "small", "medium", "large"],
        index=1,
        help="Larger = more accurate but slower. 'base' is recommended.",
    )

    language = st.selectbox(
        "🌐 Language",
        ["auto", "en", "ur", "ar", "fr", "de", "es", "zh", "ja"],
        index=0,
        help="'auto' lets Whisper detect language automatically.",
    )

    st.markdown("---")

    # ── Diarization ─────────────────────────────────────────────────────────────
    st.markdown("### 👥 Speaker Diarization")
    enable_diarization = st.checkbox(
        "Enable Speaker Diarization",
        value=False,
        help="Identify different speakers. Requires pyannote.audio + HuggingFace token.",
    )
    if enable_diarization:
        hf_token = st.text_input(
            "HuggingFace Token",
            type="password",
            help="Required for pyannote speaker diarization.",
        )
    else:
        hf_token = None

    st.markdown("---")
    st.markdown("### 📋 About")
    st.markdown(
        "Upload any **audio** or **video** meeting recording to get:\n"
        "- Full transcript\n"
        "- Meeting summary\n"
        "- Action items with owners\n"
        "- Markdown export"
    )

# ─── Session State ───────────────────────────────────────────────────────────────
for key in ["transcript", "summary", "action_items", "diarization", "segments",
            "file_info", "processing_done"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ─── Upload Section ───────────────────────────────────────────────────────────────
st.markdown("## 📁 Upload Recording")
uploaded_file = st.file_uploader(
    "Drop your meeting recording here",
    type=["mp3", "mp4", "wav", "m4a", "ogg", "webm", "mkv", "avi", "flac"],
    help="Supported: MP3, MP4, WAV, M4A, OGG, WEBM, MKV, AVI, FLAC",
)

if uploaded_file:
    file_info = get_file_info(uploaded_file)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="stat-box"><h3>📄</h3><p>{file_info["name"]}</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stat-box"><h3>{file_info["size_mb"]}</h3><p>MB File Size</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="stat-box"><h3>{file_info["ext"].upper()}</h3><p>Format</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="stat-box"><h3>✅</h3><p>Ready to Process</p></div>', unsafe_allow_html=True)

    st.markdown("---")

    # Warn if no API key
    if not openrouter_key:
        st.warning("⚠️  Please enter your OpenRouter API key in the sidebar before processing.")

    process_btn = st.button(
        "🚀 Process Meeting",
        use_container_width=True,
        disabled=not openrouter_key,
    )

    if process_btn and openrouter_key:
        uploads_dir = Path("uploads")
        uploads_dir.mkdir(exist_ok=True)

        with st.status("⚙️ Processing your meeting…", expanded=True) as status:
            try:
                # 1. Save file
                st.write("💾 Saving uploaded file…")
                saved_path = save_uploaded_file(uploaded_file, uploads_dir)

                # 2. Extract audio if video
                audio_path = saved_path
                if file_info["ext"] in ["mp4", "mkv", "avi", "webm"]:
                    st.write("🎬 Extracting audio from video…")
                    audio_path = extract_audio_from_video(saved_path)

                # 3. Transcribe
                st.write(f"🎙️ Transcribing with Whisper ({whisper_model})…")
                transcript, segments = transcribe_audio(
                    audio_path, model_size=whisper_model, language=language
                )
                st.session_state["transcript"] = transcript
                st.session_state["segments"]   = segments

                # 4. Diarization (optional)
                if enable_diarization and hf_token:
                    st.write("👥 Running speaker diarization…")
                    diarization = diarize_speakers(audio_path, hf_token, segments)
                    st.session_state["diarization"] = diarization
                else:
                    st.session_state["diarization"] = None

                # 5. LLM Processing via OpenRouter
                st.write(f"🤖 Analysing with {openrouter_model} via OpenRouter…")
                processor    = MeetingProcessor(api_key=openrouter_key, model=openrouter_model)
                summary      = processor.generate_summary(transcript)
                action_items = processor.extract_action_items(transcript)

                st.session_state["summary"]         = summary
                st.session_state["action_items"]    = action_items
                st.session_state["file_info"]       = file_info
                st.session_state["processing_done"] = True

                status.update(label="✅ Processing complete!", state="complete")

            except PermissionError as e:
                status.update(label="❌ API Key Error", state="error")
                st.error(f"🔑 {e}")
            except ConnectionError as e:
                status.update(label="❌ Connection Error", state="error")
                st.error(f"🌐 {e}")
            except Exception as e:
                status.update(label="❌ Processing failed", state="error")
                st.error(f"⚠️ {e}")

# ─── Results ─────────────────────────────────────────────────────────────────────
if st.session_state.get("processing_done"):
    st.markdown("---")
    st.markdown("""
    <div class="success-banner">
        <strong>✅ Meeting processed successfully!</strong>
        Scroll down to view transcript, summary, and action items.
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["📝 Transcript", "📊 Summary", "✅ Action Items", "📤 Export"])

    # ── Tab 1: Transcript ────────────────────────────────────────────────────────
    with tab1:
        st.markdown("### Full Meeting Transcript")
        transcript  = st.session_state["transcript"]
        diarization = st.session_state.get("diarization")

        if diarization:
            st.markdown("**Speaker-labeled transcript:**")
            for entry in diarization:
                st.markdown(
                    f'<div class="action-item">'
                    f'<span class="speaker-badge">🎤 {entry["speaker"]}</span>'
                    f'<small style="opacity:0.6">[{entry["start"]:.1f}s – {entry["end"]:.1f}s]</small><br>'
                    f'{entry["text"]}</div>',
                    unsafe_allow_html=True,
                )
        else:
            segments = st.session_state.get("segments") or []
            if segments:
                for seg in segments:
                    st.markdown(
                        f'<div class="action-item">'
                        f'<small style="opacity:0.6">[{seg["start"]:.1f}s – {seg["end"]:.1f}s]</small><br>'
                        f'{seg["text"]}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.text_area("Transcript", transcript, height=400)

        words = len(transcript.split())
        st.markdown(f"*Word count: **{words:,}** · Estimated reading time: **{words // 200 + 1} min***")

    # ── Tab 2: Summary ───────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### AI-Generated Meeting Summary")
        st.markdown(f'<div class="card">{st.session_state["summary"]}</div>', unsafe_allow_html=True)

    # ── Tab 3: Action Items ──────────────────────────────────────────────────────
    with tab3:
        st.markdown("### 📌 Extracted Action Items")
        action_items = st.session_state["action_items"]

        if not action_items:
            st.info("No action items were identified in this meeting.")
        else:
            st.markdown(f"**{len(action_items)} action item(s) identified:**")
            for i, item in enumerate(action_items, 1):
                with st.expander(f"#{i} — {item.get('task', 'Untitled Task')}", expanded=True):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.markdown(f"**👤 Assigned To:** {item.get('assignee', 'Not specified')}")
                        st.markdown(f"**📅 Deadline:** {item.get('deadline', 'Not mentioned')}")
                    with col_b:
                        priority = item.get("priority", "Medium")
                        color = {"High": "#e94560", "Medium": "#f4a261", "Low": "#40916c"}.get(priority, "#888")
                        st.markdown(f"**🔥 Priority:** <span style='color:{color}'>{priority}</span>", unsafe_allow_html=True)
                        st.markdown(f"**📂 Category:** {item.get('category', 'General')}")
                    if item.get("notes"):
                        st.markdown(f"**📝 Notes:** {item['notes']}")

    # ── Tab 4: Export ────────────────────────────────────────────────────────────
    with tab4:
        st.markdown("### 📤 Export Results")
        md_content = export_markdown(
            file_info    = st.session_state["file_info"],
            transcript   = st.session_state["transcript"],
            summary      = st.session_state["summary"],
            action_items = st.session_state["action_items"],
            diarization  = st.session_state.get("diarization"),
            segments     = st.session_state.get("segments") or [],
        )
        filename = f"meeting_report_{int(time.time())}.md"
        st.download_button(
            label="⬇️ Download Markdown Report",
            data=md_content.encode("utf-8"),
            file_name=filename,
            mime="text/markdown; charset=utf-8",
            use_container_width=True,
        )
        st.markdown("**Preview:**")
        st.code(
            md_content[:3000] + ("\n…[truncated for preview]" if len(md_content) > 3000 else ""),
            language="markdown",
        )

elif not uploaded_file:
    st.markdown("""
    <div class="card" style="text-align:center; padding:3rem;">
        <h2>👆 Upload a meeting recording to get started</h2>
        <p style="opacity:0.7">Supports MP3, MP4, WAV, M4A, OGG, WEBM, MKV, AVI, FLAC</p>
        <p style="opacity:0.5; font-size:0.9rem;">
            Transcription via Whisper (local) · Summarization via OpenRouter LLM (free)
        </p>
    </div>
    """, unsafe_allow_html=True)