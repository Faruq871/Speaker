
import io
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

st.set_page_config(
    page_title="Audio Feature Extraction | MFCC + DTW",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ Audio Feature Extraction")
st.caption("Single audio analysis using MFCC and Dynamic Time Warping (DTW).")

st.sidebar.header("Settings")

target_sr = st.sidebar.selectbox("Sample Rate", [16000, 22050, 44100], index=0)
audio_seconds = st.sidebar.slider("Maximum Duration (seconds)", 1, 60, 8)
n_mfcc = st.sidebar.selectbox("Number of MFCC Coefficients", [13, 20, 40], index=0)
n_fft = st.sidebar.selectbox("N_FFT", [512, 1024, 2048], index=1)
hop_length = st.sidebar.selectbox("Hop Length", [128, 256, 512, 1024], index=2)

st.subheader("1. Upload Audio")

uploaded_file = st.file_uploader(
    "Upload one WAV audio file",
    type=["wav"]
)

if uploaded_file is not None:

    signal, sr = librosa.load(
        io.BytesIO(uploaded_file.getvalue()),
        sr=target_sr,
        mono=True,
        duration=audio_seconds
    )

    if len(signal) == 0:
        st.error("The uploaded audio is empty.")
        st.stop()

    if len(signal) < n_fft:
        signal = np.pad(signal, (0, n_fft - len(signal)))

    duration = len(signal) / sr

    st.audio(uploaded_file)

    st.divider()
    st.subheader("2. Audio Information")

    info = {
        "File Name": uploaded_file.name,
        "Sample Rate": f"{sr:,} Hz",
        "Duration": f"{duration:.2f} seconds",
        "Channels": "Mono",
        "Total Samples": f"{len(signal):,}",
        "File Size": f"{uploaded_file.size / 1024:.2f} KB"
    }

    columns = st.columns(3)

    for i, (key, value) in enumerate(info.items()):
        columns[i % 3].metric(key, value)

    st.divider()
    st.subheader("3. Waveform")

    fig, ax = plt.subplots(figsize=(12, 4))

    librosa.display.waveshow(signal, sr=sr, ax=ax)

    ax.set_title("Audio Waveform")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("4. Mel Spectrogram")

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=64
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    fig, ax = plt.subplots(figsize=(12, 5))

    librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        ax=ax
    )

    fig.colorbar(ax.collections[0], ax=ax, format="%+2.0f dB")
    ax.set_title("Mel Spectrogram")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("5. MFCC Feature Extraction")

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    img = librosa.display.specshow(
        mfcc,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        ax=ax
    )

    fig.colorbar(img, ax=ax)
    ax.set_title(f"MFCC ({n_mfcc} Coefficients)")
    ax.set_ylabel("MFCC Coefficient")

    st.pyplot(fig)
    plt.close(fig)

    st.write(f"MFCC Matrix Shape: `{mfcc.shape}`")

    mfcc_df = pd.DataFrame(
        mfcc,
        index=[f"MFCC_{i+1}" for i in range(n_mfcc)]
    )

    st.dataframe(mfcc_df, use_container_width=True)

    st.download_button(
        "Download MFCC CSV",
        data=mfcc_df.to_csv().encode("utf-8"),
        file_name="mfcc_features.csv",
        mime="text/csv"
    )

    st.divider()
    st.subheader("6. MFCC Statistics")

    statistics = pd.DataFrame({
        "Mean": np.mean(mfcc, axis=1),
        "Standard Deviation": np.std(mfcc, axis=1),
        "Minimum": np.min(mfcc, axis=1),
        "Maximum": np.max(mfcc, axis=1)
    }, index=[f"MFCC_{i+1}" for i in range(n_mfcc)])

    st.dataframe(statistics, use_container_width=True)

    st.divider()
    st.subheader("7. DTW Demonstration")

    st.write(
        "DTW measures the alignment cost between two feature sequences. "
        "Since only one audio file is uploaded, the application compares "
        "two temporal segments from the same audio."
    )

    midpoint = mfcc.shape[1] // 2

    if midpoint >= 2 and mfcc.shape[1] - midpoint >= 2:

        col1, col2 = st.columns(2)

        with col1:
            st.metric("First Segment Frames", midpoint)

        with col2:
            st.metric("Second Segment Frames", mfcc.shape[1] - midpoint)

        first_segment = mfcc[:, :midpoint]
        second_segment = mfcc[:, midpoint:]

        D, path = librosa.sequence.dtw(
            X=first_segment,
            Y=second_segment,
            metric="euclidean"
        )

        dtw_distance = D[-1, -1] / max(len(path), 1)

        st.metric("DTW Normalized Distance", f"{dtw_distance:.4f}")

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.imshow(D, origin="lower", aspect="auto", cmap="viridis")

        path_array = np.asarray(path)
        ax.plot(path_array[:, 1], path_array[:, 0], color="red")

        ax.set_title("DTW Accumulated Cost Matrix")
        ax.set_xlabel("Second Segment")
        ax.set_ylabel("First Segment")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning("Audio is too short for DTW segment comparison.")

    st.success("Audio analysis completed successfully.")

st.divider()
st.caption("Audio Analysis | MFCC + DTW | Single WAV File")
