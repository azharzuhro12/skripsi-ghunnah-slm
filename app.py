from __future__ import annotations

import html
import os
import random
import tempfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from huggingface_hub import InferenceClient
from pydub import AudioSegment


# ============================================================
# KONFIGURASI
# ============================================================

APP_DIR = Path(__file__).resolve().parent

SR = 16_000
N_MELS = 64
N_FFT = 1_024
HOP_LENGTH = 256
TOP_DB = 30
MAX_FRAMES = 501

INPUT_SHAPE = (N_MELS, MAX_FRAMES, 1)
DROPOUT = 0.30
MIN_BENAR = 0.50

SILENCE_RMS_DBFS = -38.0
SILENCE_PEAK = 0.015
ACTIVE_DBFS = -34.0
MIN_ACTIVE_SEC = 0.50
MIN_ACTIVE_RATIO = 0.025

QWEN_ID = "Qwen/Qwen2.5-1.5B-Instruct"

MODEL_FILES = [
    APP_DIR / "model" / "best_cnn.keras"
]

METADATA_FILES = [
    APP_DIR / "data" / "metadata.csv"
]


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Ghunnah",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ======================================================
       WARNA UTAMA
       ====================================================== */

    :root {
        --red: #DC2626;
        --red-dark: #B91C1C;
        --red-light: #FEF2F2;
        --black: #111827;
        --gray: #6B7280;
        --border: #E5E7EB;
        --background: #F8FAFC;
        --white: #FFFFFF;
    }


    /* ======================================================
       BACKGROUND
       ====================================================== */

    .stApp {
        background: #F8FAFC !important;
    }

    [data-testid="stAppViewContainer"] {
        background: #F8FAFC !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    .main .block-container {
        max-width: 850px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }


    /* ======================================================
       TEXT
       ====================================================== */

    h1,
    h2,
    h3,
    h4,
    h5,
    h6 {
        color: #111827 !important;
    }

    p {
        color: #374151;
    }


    /* ======================================================
       HEADER
       ====================================================== */

    .hero {
        background: #FFFFFF;
        padding: 2rem;
        border-radius: 18px;
        border: 1px solid #E5E7EB;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.04);
    }

    .hero h1 {
        margin: 0;
        color: #111827 !important;
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }

    .hero p {
        margin-top: 0.6rem;
        margin-bottom: 0;
        color: #6B7280 !important;
        font-size: 0.95rem;
        line-height: 1.6;
    }


    /* ======================================================
       INFO BOX
       ====================================================== */

    [data-testid="stAlert"] {
        background: #FFFFFF !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 12px !important;
    }

    [data-testid="stAlert"] p {
        color: #374151 !important;
    }


    /* ======================================================
       LABEL FILE UPLOADER
       ====================================================== */

    [data-testid="stFileUploader"] label {
        color: #111827 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }


    /* ======================================================
       AREA UPLOAD
       ====================================================== */

    [data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF !important;
        border: 2px dashed #D1D5DB !important;
        border-radius: 14px !important;
        padding: 1rem !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        background: #FFFFFF !important;
        border-color: #DC2626 !important;
    }


    /* ======================================================
       TEKS DALAM AREA UPLOAD
       ====================================================== */

    [data-testid="stFileUploaderDropzoneInstructions"] {
        color: #111827 !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] * {
        color: #111827 !important;
    }

    [data-testid="stFileUploaderDropzone"] span {
        color: #111827 !important;
    }

    [data-testid="stFileUploaderDropzone"] small {
        color: #6B7280 !important;
    }


    /* ======================================================
       TOMBOL UPLOAD
       ====================================================== */

    [data-testid="stFileUploaderDropzone"] button {
        background: #FFFFFF !important;
        color: #111827 !important;
        border: 1px solid #DC2626 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    [data-testid="stFileUploaderDropzone"] button:hover {
        background: #FEF2F2 !important;
        color: #DC2626 !important;
        border-color: #DC2626 !important;
    }

    [data-testid="stFileUploaderDropzone"] button * {
        color: #111827 !important;
    }


    /* ======================================================
       FILE YANG SUDAH DIPILIH
       ====================================================== */

    [data-testid="stFileUploaderFile"] {
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 10px !important;
        color: #111827 !important;
    }

    [data-testid="stFileUploaderFile"] * {
        color: #111827 !important;
    }


    /* Nama file */

    [data-testid="stFileUploaderFile"] span {
        color: #111827 !important;
        font-weight: 600 !important;
    }


    /* Ukuran file */

    [data-testid="stFileUploaderFile"] small {
        color: #6B7280 !important;
    }


    /* ======================================================
       TOMBOL HAPUS FILE / X
       ====================================================== */

    [data-testid="stFileUploaderFile"] button {
        background: #FFFFFF !important;
        color: #DC2626 !important;
        border: none !important;
        border-radius: 50% !important;
    }

    [data-testid="stFileUploaderFile"] button:hover {
        background: #FEF2F2 !important;
        color: #B91C1C !important;
    }

    [data-testid="stFileUploaderFile"] button svg {
        color: #DC2626 !important;
        fill: #DC2626 !important;
    }


    /* ======================================================
       ICON / PLUS
       ====================================================== */

    [data-testid="stFileUploaderDropzone"] svg {
        color: #DC2626 !important;
    }


    /* ======================================================
       AUDIO PLAYER
       ====================================================== */

    [data-testid="stAudio"] {
        background: #FFFFFF !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 12px !important;
        padding: 0.4rem !important;
    }


    /* ======================================================
       TOMBOL ANALISIS
       ====================================================== */

    .stButton > button {
        background: #DC2626 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        height: 3rem !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background: #B91C1C !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }

    .stButton > button p {
        color: #FFFFFF !important;
    }


    /* ======================================================
       FEEDBACK
       ====================================================== */

    .feedback-card {
        background: #FFFFFF;
        padding: 1.2rem 1.3rem;
        border-radius: 14px;
        border: 1px solid #E5E7EB;
        border-left: 4px solid #DC2626;
        box-shadow: 0 3px 12px rgba(0, 0, 0, 0.04);
        color: #111827 !important;
        line-height: 1.7;
    }

    .feedback-card * {
        color: #111827 !important;
    }


    /* ======================================================
       CAPTION
       ====================================================== */

    [data-testid="stCaptionContainer"] {
        color: #6B7280 !important;
    }

    [data-testid="stCaptionContainer"] p {
        color: #6B7280 !important;
    }


    /* ======================================================
       DIVIDER
       ====================================================== */

    hr {
        border-color: #E5E7EB !important;
    }


    /* ======================================================
       SPINNER
       ====================================================== */

    [data-testid="stSpinner"] {
        color: #DC2626 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SECRET
# ============================================================

def get_secret(
    name: str,
    default: str = ""
) -> str:

    try:
        return str(
            st.secrets[name]
        ).strip()

    except Exception:
        return str(
            os.getenv(
                name,
                default
            )
        ).strip()


HF_TOKEN = get_secret("HF_TOKEN")

HF_PROVIDER = get_secret(
    "HF_PROVIDER",
    "auto"
) or "auto"


# ============================================================
# MODEL CNN
# ============================================================

def build_model() -> tf.keras.Model:

    inputs = tf.keras.Input(
        shape=INPUT_SHAPE,
        name="logmel_spectrogram",
    )

    x = inputs

    for filters in (16, 32, 64):

        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
        )(x)

        x = tf.keras.layers.BatchNormalization()(x)

        x = tf.keras.layers.ReLU()(x)

        x = tf.keras.layers.MaxPooling2D(
            (2, 1)
        )(x)

    x = tf.keras.layers.SpatialDropout2D(
        0.15
    )(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(
        x
    )

    x = tf.keras.layers.Dropout(
        DROPOUT
    )(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu"
    )(x)

    x = tf.keras.layers.Dropout(
        DROPOUT / 2
    )(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid",
        name="probability",
    )(x)

    return tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="GhunnahCNN",
    )


def find_model_path() -> Path | None:

    return next(
        (
            path
            for path in MODEL_FILES
            if path.exists()
        ),
        None,
    )


@st.cache_resource(
    show_spinner="Memuat model CNN..."
)
def load_model(
    path_text: str
) -> tf.keras.Model:

    path = Path(path_text)

    try:

        model = tf.keras.models.load_model(
            path,
            compile=False,
        )

    except Exception:

        model = build_model()

        model.load_weights(path)

    expected = (
        None,
        N_MELS,
        MAX_FRAMES,
        1,
    )

    if tuple(
        model.input_shape
    ) != expected:

        raise ValueError(
            f"Input model harus {expected}, "
            f"tetapi diperoleh "
            f"{model.input_shape}."
        )

    return model


# ============================================================
# AUDIO
# ============================================================

class SilentAudioError(Exception):
    """Audio terlalu hening atau tidak cukup aktif."""


def decode_audio(
    audio_bytes: bytes,
    filename: str,
) -> np.ndarray:

    suffix = (
        Path(filename).suffix.lower()
        or ".audio"
    )

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False,
    ) as temp:

        temp.write(audio_bytes)

        temp_path = Path(
            temp.name
        )

    try:

        try:

            waveform, _ = librosa.load(
                temp_path,
                sr=SR,
                mono=True,
            )

        except Exception:

            segment = (
                AudioSegment
                .from_file(temp_path)
                .set_channels(1)
                .set_frame_rate(SR)
            )

            samples = np.asarray(
                segment.get_array_of_samples(),
                dtype=np.float32,
            )

            scale = float(
                1 << (
                    8
                    * segment.sample_width
                    - 1
                )
            )

            waveform = (
                samples
                / max(
                    scale,
                    1.0
                )
            )

        return np.asarray(
            waveform,
            dtype=np.float32,
        )

    finally:

        temp_path.unlink(
            missing_ok=True
        )


def validate_audio(
    waveform: np.ndarray
) -> None:

    waveform = np.nan_to_num(
        np.asarray(
            waveform,
            dtype=np.float32
        )
    )

    if waveform.size == 0:
        raise SilentAudioError()

    peak = float(
        np.max(
            np.abs(waveform)
        )
    )

    rms = float(
        np.sqrt(
            np.mean(
                waveform ** 2
            ) + 1e-12
        )
    )

    rms_dbfs = (
        20
        * np.log10(
            max(
                rms,
                1e-12
            )
        )
    )

    if (
        peak < SILENCE_PEAK
        or rms_dbfs < SILENCE_RMS_DBFS
    ):
        raise SilentAudioError()

    frame_rms = librosa.feature.rms(
        y=waveform,
        frame_length=2048,
        hop_length=512,
    )[0]

    frame_dbfs = (
        20
        * np.log10(
            np.maximum(
                frame_rms,
                1e-12
            )
        )
    )

    active = (
        frame_dbfs >= ACTIVE_DBFS
    )

    active_frames = int(
        active.sum()
    )

    total_frames = max(
        len(active),
        1
    )

    active_sec = (
        active_frames
        * 512
        / SR
    )

    active_ratio = (
        active_frames
        / total_frames
    )

    if (
        active_sec < MIN_ACTIVE_SEC
        or active_ratio < MIN_ACTIVE_RATIO
    ):
        raise SilentAudioError()

    peak_to_rms = (
        peak
        / max(
            rms,
            1e-12
        )
    )

    if (
        peak_to_rms > 35
        and active_sec < 1.0
    ):
        raise SilentAudioError()


def preprocess_audio(
    audio_bytes: bytes,
    filename: str,
) -> np.ndarray:

    waveform = decode_audio(
        audio_bytes,
        filename,
    )

    validate_audio(
        waveform
    )

    waveform, _ = (
        librosa.effects.trim(
            waveform,
            top_db=TOP_DB,
        )
    )

    validate_audio(
        waveform
    )

    mel = (
        librosa.feature.melspectrogram(
            y=waveform,
            sr=SR,
            n_mels=N_MELS,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            power=2.0,
        )
    )

    logmel = librosa.power_to_db(
        mel,
        ref=np.max,
    )

    logmel = (
        logmel
        - logmel.mean()
    ) / (
        logmel.std()
        + 1e-8
    )

    if (
        logmel.shape[1]
        > MAX_FRAMES
    ):

        logmel = logmel[
            :,
            :MAX_FRAMES
        ]

    elif (
        logmel.shape[1]
        < MAX_FRAMES
    ):

        pad_width = (
            MAX_FRAMES
            - logmel.shape[1]
        )

        logmel = np.pad(
            logmel,
            (
                (0, 0),
                (0, pad_width)
            ),
            mode="constant",
            constant_values=float(
                logmel.min()
            ),
        )

    return logmel[
        ...,
        np.newaxis
    ].astype(
        np.float32
    )


# ============================================================
# FEEDBACK
# ============================================================

@st.cache_data(
    show_spinner=False
)
def load_feedback() -> dict[int, list[str]]:

    path = next(
        (
            p
            for p in METADATA_FILES
            if p.exists()
        ),
        None,
    )

    if path is None:

        return {
            0: [
                "Ghunnah sudah terdengar jelas."
            ],
            1: [
                "Ghunnah perlu diperbaiki agar sesuai kaidah tajwid."
            ],
        }

    df = pd.read_csv(
        path
    )

    required = {
        "label",
        "error_explanation"
    }

    if not required.issubset(
        df.columns
    ):

        raise ValueError(
            "Metadata harus memiliki kolom "
            "`label` dan `error_explanation`."
        )

    feedback = {
        0: [],
        1: []
    }

    for label in (
        0,
        1
    ):

        feedback[label] = (
            df.loc[
                df["label"].astype(int)
                == label,
                "error_explanation",
            ]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )

    return feedback


def one_sentence(
    text: str
) -> str:

    text = (
        " ".join(
            str(text).split()
        ).strip()
    )

    if not text:
        return ""

    for symbol in ".!?":

        index = text.find(
            symbol
        )

        if index >= 0:

            return text[
                : index + 1
            ]

    return (
        text.rstrip(".!?")
        + "."
    )


def generate_feedback(
    status: str,
    base_feedback: str,
) -> str:

    if not HF_TOKEN:
        return base_feedback

    system_prompt = (
        "Anda adalah guru ngaji profesional. "
        "Buat tepat satu kalimat Bahasa Indonesia yang formal, natural, "
        "santun, dan memotivasi. Jangan menambah informasi baru atau "
        "mengubah inti kalimat dasar. Fokus pada bacaan ghunnah. "
        "Keluarkan hanya satu kalimat."
    )

    try:

        client = InferenceClient(
            provider=HF_PROVIDER,
            api_key=HF_TOKEN,
            timeout=60,
        )

        result = client.chat_completion(
            model=QWEN_ID,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": (
                        f"Status: {status}\n"
                        f"Kalimat dasar: {base_feedback}"
                    ),
                },
            ],
            max_tokens=80,
            temperature=0.4,
        )

        generated = (
            result.choices[0]
            .message.content
            if result.choices
            else ""
        )

        return (
            one_sentence(
                generated
            )
            or base_feedback
        )

    except Exception:

        return base_feedback


# ============================================================
# PREDICTION
# ============================================================

def predict(
    model: tf.keras.Model,
    audio_bytes: bytes,
    filename: str,
) -> tuple[int, str]:

    x = preprocess_audio(
        audio_bytes,
        filename,
    )

    probability_wrong = float(
        model(
            np.expand_dims(
                x,
                axis=0
            ),
            training=False,
        )
        .numpy()
        .reshape(-1)[0]
    )

    probability_wrong = float(
        np.clip(
            probability_wrong,
            0.0,
            1.0
        )
    )

    probability_correct = (
        1.0
        - probability_wrong
    )

    label = (
        0
        if probability_correct >= MIN_BENAR
        else 1
    )

    status = (
        "BENAR"
        if label == 0
        else "SALAH"
    )

    return label, status


# ============================================================
# ANALISIS
# ============================================================

def run_analysis(
    model: tf.keras.Model,
    feedbacks: dict[int, list[str]],
    audio_bytes: bytes,
    filename: str,
) -> None:

    try:

        label, status = predict(
            model,
            audio_bytes,
            filename,
        )

        options = (
            feedbacks.get(label)
            or [
                (
                    "Ghunnah sudah terdengar jelas."
                    if label == 0
                    else
                    "Ghunnah perlu diperbaiki agar sesuai kaidah tajwid."
                )
            ]
        )

        base_feedback = random.choice(
            options
        )

        with st.spinner(
            "Menyusun umpan balik..."
        ):

            feedback = generate_feedback(
                status,
                base_feedback,
            )

        st.subheader(
            "Umpan Balik"
        )

        st.markdown(
            f"""
            <div class="feedback-card">
                {html.escape(feedback)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    except SilentAudioError:

        st.warning(
            "Suara tidak terdengar atau terlalu pelan."
        )

    except Exception as error:

        st.error(
            f"Audio tidak dapat dianalisis. Detail: {error}"
        )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>Ghunnah</h1>

        <p>
            Analisis bacaan ghunnah menggunakan model CNN
            dengan umpan balik yang sederhana dan mudah dipahami.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# INFORMASI
# ============================================================

st.info(
    "Silakan upload rekaman bacaan Surah Maryam ayat 4, 5, 7, atau 8."
)


# ============================================================
# LOAD MODEL
# ============================================================

model_path = find_model_path()

if model_path is None:

    st.error(
        "Model CNN belum ditemukan."
    )

    st.stop()


try:

    cnn_model = load_model(
        str(model_path)
    )

    feedback_data = load_feedback()

except Exception as error:

    st.error(
        str(error)
    )

    st.stop()


# ============================================================
# UPLOAD AUDIO
# ============================================================

uploaded = st.file_uploader(
    "Pilih file audio",
    type=[
        "wav",
        "mp3",
        "m4a",
        "mp4",
        "ogg",
        "flac",
    ],
    help=(
        "Format yang didukung: "
        "WAV, MP3, M4A, MP4, OGG, dan FLAC."
    ),
)


# ============================================================
# JIKA FILE SUDAH DIPILIH
# ============================================================

if uploaded is not None:

    audio_bytes = uploaded.getvalue()

    st.audio(
        audio_bytes
    )

    st.write("")

    if st.button(
        "Analisis File Audio",
        type="primary",
        use_container_width=True,
        key="analyze_upload",
    ):

        run_analysis(
            cnn_model,
            feedback_data,
            audio_bytes,
            uploaded.name,
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "CNN menentukan hasil klasifikasi bacaan. "
    "Qwen hanya menyusun ulang umpan balik dan tidak mengubah keputusan CNN."
)
