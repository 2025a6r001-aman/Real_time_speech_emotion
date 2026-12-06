import zipfile
import tempfile
import sys
from pathlib import Path
import io

import streamlit as st
import soundfile as sf

# Project folder
ROOT = Path(__file__).resolve().parent

# Make the existing ser package available
sys.path.insert(0, str(ROOT / "src"))

from ser.predict import EmotionPredictor
from huggingface_hub import snapshot_download


# Page settings
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)

# Load the trained model only once
@st.cache_resource(show_spinner="Downloading and loading your trained model...")

@st.cache_resource(show_spinner="Downloading and loading your trained model...")
def load_predictor():

    # Download the Hugging Face repository
    repo_path = Path(
        snapshot_download(
            repo_id="aman-0178/speech-emotion-recognition"
        )
    )

    # Find the ZIP file
    zip_path = repo_path / "model (1).zip"

    # Extract the ZIP into a temporary folder
    extract_path = Path(tempfile.gettempdir()) / "speech_emotion_model"

    model_path = extract_path / "model"

    if not (model_path / "config.json").exists():
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_path)

    # Load the actual trained model
    predictor = EmotionPredictor(
        model_dir=model_path,
        device="cpu",
        verbose=False
    )

    if predictor.fallback:
        raise RuntimeError("The trained project model was not loaded.")

    return predictor


# Main heading
st.title("🎙️ Speech Emotion Recognition")
st.write(
    "Upload an audio file or record your voice "
    "to estimate emotion-related acoustic patterns."
)

st.info(
    "This model was trained on acted speech from 24 actors "
    "using the RAVDESS dataset."
)

# Audio options
st.subheader("1. Upload an audio file")

uploaded_file = st.file_uploader(
    "Choose an audio file",
    type=["wav", "flac", "ogg"]
)

st.subheader("2. Record your voice")

recorded_audio = st.audio_input(
    "Click to record your voice",
    sample_rate=16000
)

# Choose the available audio
audio = uploaded_file if uploaded_file is not None else recorded_audio

if audio is not None:

    st.audio(audio)

    if st.button("Analyze Emotion", type="primary"):

        try:
            # Load model
            predictor = load_predictor()

            # Read audio
            audio_data, sample_rate = sf.read(
                io.BytesIO(audio.getvalue()),
                dtype="float32",
                always_2d=False
            )

            # Predict emotion
            predictions = predictor.predict(
                audio_data,
                sr=sample_rate
            )

            # Display result
            top_prediction = predictions[0]

            st.divider()
            st.subheader("3. Emotion Analysis Results")

            st.success(
                f"Predicted emotion: {top_prediction['label'].upper()}"
            )

            st.metric(
                "Confidence score",
                f"{top_prediction['score'] * 100:.1f}%"
            )

            st.subheader("All Emotion Scores")

            for item in predictions:
                percentage = item["score"] * 100

                st.write(
                    f"**{item['label'].capitalize()}** — "
                    f"{percentage:.1f}%"
                )

                st.progress(float(item["score"]))

            st.caption(
                "Predictions are estimates from acoustic patterns, "
                "not measurements of anyone's real emotional state."
            )

        except Exception as error:
            st.error(f"Something went wrong: {error}")

else:
    st.caption("Upload an audio file or record your voice to begin.")
