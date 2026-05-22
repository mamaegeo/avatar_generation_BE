from fastapi import FastAPI, UploadFile, File
import shutil
import uuid
import os
import subprocess

app = FastAPI()

WAV2LIP_CHECKPOINT = "checkpoints/wav2lip.pth"

@app.post("/generate-avatar")
async def generate_avatar(
    image: UploadFile = File(...),
    audio: UploadFile = File(...)
):
    job_id = str(uuid.uuid4())

    input_dir = f"temp/{job_id}"
    os.makedirs(input_dir, exist_ok=True)

    image_path = f"{input_dir}/face.png"
    audio_path = f"{input_dir}/audio.wav"
    output_path = f"{input_dir}/output.mp4"

    # save uploads
    with open(image_path, "wb") as f:
        shutil.copyfileobj(image.file, f)

    with open(audio_path, "wb") as f:
        shutil.copyfileobj(audio.file, f)

    # call your wav2lip script (IMPORTANT: keep CLI version)
    cmd = [
        "python",
        "inference.py",
        "--checkpoint_path", WAV2LIP_CHECKPOINT,
        "--face", image_path,
        "--audio", audio_path,
        "--outfile", output_path
    ]

    subprocess.run(cmd, check=True)

    return {
        "video_path": output_path
    }