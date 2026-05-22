# Use Python 3.6
FROM python:3.6-stretch

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install OS packages
RUN apt-get update && apt-get install -y \
    git wget ffmpeg libsm6 libxext6 libxrender-dev libglib2.0-0 \
    build-essential cmake pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy Wav2Lip files
COPY . /app/Wav2Lip/

# Remove requirements.txt so pip doesn't auto-install it
WORKDIR /app/Wav2Lip
RUN rm -f requirements.txt

# Install all Python dependencies
RUN pip install \
    opencv-contrib-python==4.1.0.25 \
    opencv-python==4.1.0.25 \
    librosa==0.7.0 \
    numpy==1.17.1 \
    torch==1.1.0 \
    torchvision==0.3.0 \
    tqdm==4.45.0 \
    numba==0.48 \
    resampy==0.2.2

WORKDIR /app/Wav2Lip
CMD ["python", "inference_realtime.py"]
