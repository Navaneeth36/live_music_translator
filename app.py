import streamlit as st
import time
import torch
from transcribe import LiveTranscriber
from translate import translate_to_english

# --- CONFIG ---
st.set_page_config(page_title="LyricTranslate LIVE", layout="wide")

LANGUAGES = {
    "Auto-Detect": None,
    "English": "en", "Spanish": "es", "French": "fr", "German": "de",
    "Italian": "it", "Portuguese": "pt", "Russian": "ru",
    "Japanese": "ja", "Korean": "ko", "Mandarin": "zh"
}

# --- SESSION STATE ---
if "transcriber" not in st.session_state:
    st.session_state.transcriber = None
    st.session_state.original = []
    st.session_state.english = []
    st.session_state.running = False
    st.session_state.source_language_code = None

# --- UI ---
st.markdown("""
<h1 style='text-align: center; color: white;'>Optimized Live Lyric Translator</h1>
<p style='text-align: center; color: #ccc;'>
    Real-time transcription (48kHz stereo → 16kHz mono) + NLLB translation
</p>
""", unsafe_allow_html=True)

colA, colB, colC = st.columns([1, 1, 1])
with colA:
    selected = st.selectbox("Source Language Hint", list(LANGUAGES.keys()), key="lang_select")
    st.session_state.source_language_code = LANGUAGES[selected]
with colB:
    start_btn = st.button("Start Listening", use_container_width=True, disabled=st.session_state.running)
with colC:
    stop_btn = st.button("Stop Listening", use_container_width=True, disabled=not st.session_state.running)

left, right = st.columns(2)
with left:
    st.subheader("Original Transcription")
    original_box = st.empty()
with right:
    st.subheader("English Translation")
    translation_box = st.empty()

def update_ui():
    original_box.code("\n".join(st.session_state.original[-10:]), language="text")
    translation_box.code("\n".join(st.session_state.english[-10:]), language="text")

# --- LOGIC ---
if stop_btn and st.session_state.running:
    if st.session_state.transcriber:
        st.session_state.transcriber.stop()
    st.session_state.transcriber = None
    st.session_state.running = False
    st.warning("Stopped listening.")
    st.rerun()

if start_btn and not st.session_state.running:
    if st.session_state.transcriber:
        st.session_state.transcriber.stop()
    trans = LiveTranscriber(st.session_state.source_language_code)
    trans.start()
    st.session_state.transcriber = trans
    st.session_state.running = True
    st.session_state.original = []
    st.session_state.english = []
    st.success(f"Listening... ({selected})")
    st.rerun()

if st.session_state.running and st.session_state.transcriber:
    new_texts = st.session_state.transcriber.get_text()
    for text in new_texts:
        st.session_state.original.append(text)
        translated = translate_to_english(text, st.session_state.source_language_code)
        st.session_state.english.append(translated)
    update_ui()

st.markdown("<hr>", unsafe_allow_html=True)
st.caption("Faster-Whisper (int8) + NLLB 600M | 48kHz stereo → 16kHz mono")

if st.session_state.running:
    time.sleep(0.5)
    st.rerun()