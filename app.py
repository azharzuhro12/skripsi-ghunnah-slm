from __future__ import annotations

import os
import tempfile
from pathlib import Path

import librosa
import numpy as np
import streamlit as st
import tensorflow as tf
from pydub import AudioSegment


# ============================================================
# CONFIG
# ============================================================

APP_DIR = Path(__file__).resolve().parent

SR = 16_000
N_MELS = 64
N_FFT = 1_024
HOP_LENGTH = 256
MAX_FRAMES = 501
DROPOUT = 0.30
MIN_BENAR = 0.50

MODEL_PATH = APP_DIR / "model" / "best_cnn.keras"


# ============================================================
# PAGE & STYLE
# ============================================================

st.set_page_config(
    page_title="Ghunnah",
    page_icon="🎙️",
    layout="centered",
)

st.markdown("""
<style>

.stApp {
    background: #eeeeee;
}

.block-container {
    max-width: 760px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header */
.hero {
    background: white;
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #ddd;
    margin-bottom: 20px;
}

.hero h1 {
    color: #d32f2f;
    margin: 0;
    font-size: 32px;
}

.hero p {
    color: #666;
    margin: 8px 0 0;
}

/* Card */
.card {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #ddd;
    margin-bottom: 18px;
}

.title {
    color: #222;
    font-size: 19px;
    font-weight: 700;
}

.text {
    color: #666;
    font-size: 14px;
    margin-top: 5px;
}

/* Upload */
[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #ccc;
    border-radius: 14px;
    padding: 10px;
}

[data-testid="stFileUploaderDropzone"] {
    background: #fafafa !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] {
    color: #333 !important;
}

/* Button */
.stButton > button {
    width: 100%;
    background: #d32f2f;
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 11px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #b71c1c;
}

/* Result */
.result {
    background: white;
    padding: 24px;
    border-radius: 16px;
    border: 1px solid #ddd;
    text-align: center;
    margin-top: 18px;
}

.result small {
    color: #777;
}

.result h2 {
    color: #d32f2f;
    margin: 5px 0;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL
# ============================================================

def build_model():
    inputs = tf.keras.Input(
        shape=(N_MELS, MAX_FRAMES, 1)
    )

    x = inputs

    for filters in (16, 32, 64):
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same"
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D((2, 1))(x)

    x = tf.keras.layers.SpatialDropout2D(0.15)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(DROPOUT)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    x = tf.keras.layers.Dropout(DROPOUT / 2)(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    return tf.keras.Model(inputs, outputs)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"Model tidak ditemukan:\n{MODEL_PATH}")
        st.stop()

    try:
        return tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )
    except Exception:
        model = build_model()
        model.load_weights(MODEL_PATH)
        return model


# ============================================================
# AUDIO
# ============================================================

class SilentAudioError(Exception):
    pass


def decode_audio(audio_bytes, filename):
    suffix = Path(filename).suffix or ".audio"

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False
    ) as temp:

        temp.write(audio_bytes)
        path = temp.name

    try:
        try:
            audio, _ = librosa.load(
                path,
                sr=SR,
                mono=True
            )

        except Exception:
            segment = (
                AudioSegment
                .from_file(path)
                .set_channels(1)
                .set_frame_rate(SR)
            )

            samples = np.asarray(
                segment.get_array_of_samples(),
                dtype=np.float32
            )

            scale = 1 << (
                8 * segment.sample_width - 1
            )

            audio = samples / scale

        return np.asarray(audio, dtype=np.float32)

    finally:
        os.remove(path)


def validate_audio(audio):
    audio = np.nan_to_num(audio)

    if len(audio) == 0:
        raise SilentAudioError()

    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))

    if peak < 0.015 or rms < 0.01:
        raise SilentAudioError()


# ============================================================
# PREPROCESSING
# ============================================================

def make_spectrogram(audio):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )

    mel = librosa.power_to_db(mel, ref=np.max)

    # Normalisasi
    mel = (mel - mel.min()) / (
        mel.max() - mel.min() + 1e-8
    )

    # Sesuaikan jumlah frame
    if mel.shape[1] < MAX_FRAMES:
        mel = np.pad(
            mel,
            ((0, 0), (0, MAX_FRAMES - mel.shape[1]))
        )

    else:
        mel = mel[:, :MAX_FRAMES]

    return mel[np.newaxis, ..., np.newaxis]


# ============================================================
# UI
# ============================================================

st.markdown("""
<div class="hero">
    <h1>Ghunnah</h1>
    <p>
        Analisis pengucapan ghunnah menggunakan
        teknologi Artificial Intelligence.
    </p>
</div>
""", unsafe_allow_html=True)


st.markdown("""
<div class="card">
    <div class="title">🎙️ Upload Audio</div>
    <div class="text">
        Upload rekaman suara dengan format WAV, MP3,
        M4A, OGG, atau FLAC.
    </div>
</div>
""", unsafe_allow_html=True)


uploaded = st.file_uploader(
    "Upload audio",
    type=["wav", "mp3", "m4a", "ogg", "flac"],
    label_visibility="collapsed"
)


# ============================================================
# ANALYSIS
# ============================================================

if uploaded:

    st.audio(uploaded)

    if st.button("🔍 Analisis Audio"):

        try:
            with st.spinner("Menganalisis audio..."):

                audio = decode_audio(
                    uploaded.getvalue(),
                    uploaded.name
                )

                validate_audio(audio)

                x = make_spectrogram(audio)

                model = load_model()

                probability = float(
                    model.predict(x, verbose=0)[0][0]
                )

                result = (
                    "Ghunnah Terdeteksi"
                    if probability >= MIN_BENAR
                    else "Ghunnah Tidak Terdeteksi"
                )

                confidence = probability * 100

            st.markdown(f"""
            <div class="result">
                <small>Hasil Analisis</small>
                <h2>{result}</h2>
                <p>
                    Tingkat keyakinan:
                    <b>{confidence:.1f}%</b>
                </p>
            </div>
            """, unsafe_allow_html=True)

        except SilentAudioError:
            st.error(
                "Audio terlalu hening. "
                "Silakan gunakan rekaman yang lebih jelas."
            )

        except Exception as e:
            st.error(
                f"Terjadi kesalahan: {e}"
            )
