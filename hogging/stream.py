import streamlit as st
import tempfile
import os
import sys

st.set_page_config(page_title="Wav2Vec2 Transcriber", page_icon="🎙️", layout="centered")

st.title("🎙️ Audio Transcriber")
st.caption("Powered by Facebook Wav2Vec2 (HuggingFace Transformers) — your notebook model")

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
**Model:** `facebook/wav2vec2-base-960h`  
**Framework:** HuggingFace Transformers  
**Sampling rate:** 16 kHz (auto-resampled)

**Supported formats:**  
WAV · MP3 · M4A · OGG · FLAC

**Note:** First run downloads the model (~360 MB). Subsequent runs use the cached version.
    """)
    st.markdown("---")
    st.info("For best results use clear English speech with minimal background noise.")


@st.cache_resource(show_spinner="Loading Wav2Vec2 model… (first time only)")
def get_transcriber():
    """Import and warm up the model — cached across reruns."""
    from transcriber import load_model
    return load_model()

uploaded_file = st.file_uploader(
    "Upload your audio file",
    type=["wav", "mp3", "m4a", "ogg", "flac"],
    help="Drag and drop or click to browse"
)

if uploaded_file:
    st.audio(uploaded_file)
    st.write(f"**File:** `{uploaded_file.name}` &nbsp;|&nbsp; **Size:** {uploaded_file.size / 1024:.1f} KB")

    if st.button("📝 Transcribe", use_container_width=True, type="primary"):

      
        ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        try:
           
            with st.spinner("Loading model…"):
                get_transcriber()

          
            with st.spinner("Transcribing audio with Wav2Vec2…"):
                from transcriber import transcribe_audio
                transcript = transcribe_audio(tmp_path)

            os.unlink(tmp_path)

          
            st.success("✅ Transcription complete!")
            st.subheader("📄 Transcript")
            st.text_area("", value=transcript, height=250, label_visibility="collapsed")

            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="⬇️ Download as .txt",
                    data=transcript,
                    file_name=uploaded_file.name.rsplit(".", 1)[0] + "_transcript.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            with col2:
                word_count = len(transcript.split())
                st.metric("Word count", word_count)

        except Exception as e:
            os.unlink(tmp_path)
            st.error(f"❌ Error during transcription: {e}")
            st.exception(e)

else:
    st.info("👆 Upload an audio file above to get started.")
