import streamlit as st
import time
from transcribe import LiveTranscriber
from translate import translate_to_english

# --- CONFIGURATION ---
st.set_page_config(page_title="LyricTranslate LIVE", layout="wide")

# --------------------------------------
# 1. State Initialization
# --------------------------------------
# We initialize all session state variables once to maintain continuity across Streamlit reruns.
if "transcriber" not in st.session_state:
    st.session_state.transcriber = None
    st.session_state.original = []
    st.session_state.english = []
    st.session_state.running = False


# --- UI LAYOUT ---

# --------------------------------------
#   Page Title
# --------------------------------------
st.markdown(
    """
    <h1 style='text-align: center; color: white;'>🎵 Live Lyric Translator 🎵</h1>
    <p style='text-align: center; color: #cccccc; font-size: 18px;'>
        Hold your laptop mic to music → English lyrics appear in real time
    </p>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------
#   BUTTONS
# --------------------------------------
colA, colB = st.columns([1, 1])
with colA:
    start_btn = st.button(
        "🟢 Start Listening",
        use_container_width=True,
        key="start_button"
    )
with colB:
    stop_btn = st.button(
        "🔴 Stop Listening",
        use_container_width=True,
        key="stop_button"
    )


# --------------------------------------
#   TEXT BOXES (st.empty() for dynamic content)
# --------------------------------------
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("🎤 Original Lyrics")
    # Use st.empty() placeholder to update text later without re-drawing the whole UI
    original_box = st.empty()

with right_col:
    st.subheader("🌐 English Translation")
    translation_box = st.empty()


# --------------------------------------
#   Update UI Function
# --------------------------------------
def update_ui():
    # Only display the last 8 lines to keep the output box readable
    original_box.code("\n".join(st.session_state.original[-8:]))
    translation_box.code("\n".join(st.session_state.english[-8:]))


# --- RUNTIME LOGIC ---

# --------------------------------------
#   STOP LISTENING (Prioritize stop logic)
# --------------------------------------
# Process the stop button click first to ensure the 'running' state is immediately set to False.
if stop_btn and st.session_state.running:
    if st.session_state.transcriber:
        st.session_state.transcriber.stop()
        st.session_state.transcriber = None # Clear the instance
    st.session_state.running = False
    st.warning("🔴 Stopped listening.")


# --------------------------------------
#   START LISTENING
# --------------------------------------
if start_btn and not st.session_state.running:
    # Always clean up any previous transcriber instance before starting a new thread
    if st.session_state.transcriber:
        try:
            st.session_state.transcriber.stop()
            st.session_state.transcriber = None
        except:
            pass # Ignore errors during cleanup

    # Initialize and start the background thread
    trans = LiveTranscriber() 
    trans.start()
    st.session_state.transcriber = trans
    st.session_state.running = True
    # Reset transcription history
    st.session_state.original = []
    st.session_state.english = []
    st.success("🟢 Listening... Hold your microphone near the speakers.")
    # Force an immediate rerun to jump into the polling loop
    st.rerun()


# --------------------------------------
#   POLL NEW TEXT
# --------------------------------------
# This is the polling check executed on every Streamlit rerun.
if st.session_state.running and st.session_state.transcriber:
    # Check the queue for new results pushed by the background thread
    new_texts = st.session_state.transcriber.get_text()

    for text in new_texts:
        st.session_state.original.append(text)
        # Call the translation module for the English text
        st.session_state.english.append(translate_to_english(text))

# Always update the UI elements with the latest text list
update_ui()

# --- FOOTER ---
st.markdown("<hr>", unsafe_allow_html=True)
st.caption("Powered by Whisper + NLLB | Fully Offline | Streamlit UI")

# --------------------------------------
#   2. Auto-refresh Loop (The key to "Live" updating)
# --------------------------------------
# Must be the last instruction! If the app is marked as running, we force a refresh 
# after a short pause, which kicks off the script again from the top.
# This loop continually polls the background thread for new audio output.
if st.session_state.running:
    time.sleep(1) # Slow down the loop slightly to reduce CPU usage
    st.rerun() # Forces Streamlit to execute the script again