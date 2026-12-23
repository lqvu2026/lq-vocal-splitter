"""Server for the MP3 Vocal & Instrumental Splitter (runs on Modal).

Deploy:  modal deploy modal_app.py
Needs a Modal secret named "vocal-splitter" containing APP_PASSCODE.

Audio lifecycle: the upload is deleted as soon as it has been separated; the
results are deleted when the browser has downloaded them, or by the hourly
cleanup if the browser never comes back.
"""
import hmac
import os
import shutil
import subprocess
import time
import uuid

import modal

APP_NAME = "vocal-splitter"
MAX_BYTES = 50 * 1024 * 1024
MAX_SECONDS = 10 * 60
KEEP_SECONDS = 60 * 60
RATE = 44100
JOBS = "/jobs"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("vocal-splitter-jobs", create_if_missing=True)
calls = modal.Dict.from_name("vocal-splitter-calls", create_if_missing=True)
stages = modal.Dict.from_name("vocal-splitter-stages", create_if_missing=True)


def download_model():
    from demucs.pretrained import get_model
    get_model("htdemucs_ft")


gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    # torch is pinned: newer releases cannot load the Demucs 4.0.1 checkpoints.
    .pip_install("torch==2.5.1", "torchaudio==2.5.1", "demucs==4.0.1", "numpy<2")
    .run_function(download_model)
)
web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]")


@app.function(image=gpu_image, gpu="T4", volumes={JOBS: volume}, timeout=600,
              max_containers=1, scaledown_window=20)
def separate(job_id: str):
    import numpy as np
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    volume.reload()
    folder = f"{JOBS}/{job_id}"
    source = f"{folder}/input.mp3"
    try:
        stages[job_id] = "loading"
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", source, "-t", str(MAX_SECONDS + 1),
             "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-"],
            capture_output=True)
        if raw.returncode != 0 or not raw.stdout:
            return {"error": "This file is damaged or is not a real MP3."}
        audio = np.frombuffer(raw.stdout, dtype=np.float32).reshape(-1, 2).T.copy()
        if audio.shape[1] > MAX_SECONDS * RATE:
            return {"error": "The song is longer than 10 minutes."}

        bag = get_model("htdemucs_ft")
        # htdemucs_ft is four specialists; only the vocal one is needed here.
        model = bag.models[bag.sources.index("vocals")]
        mix = torch.from_numpy(audio)
        ref = mix.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8

        stages[job_id] = "separating"
        out = apply_model(model, ((mix - mean) / std)[None], device="cuda",
                          split=True, overlap=0.25, shifts=1)[0]
        vocals = out[model.sources.index("vocals")].cpu() * std + mean
        instrumental = mix - vocals

        stages[job_id] = "preparing"
        for name, stem in (("vocals", vocals), ("instrumental", instrumental)):
            # Turn down only if the stem would clip.
            stem = stem / max(1.0, float(stem.abs().max()))
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2",
                 "-ar", str(RATE), "-i", "-", "-b:a", "256k", f"{folder}/{name}.mp3"],
                input=stem.T.contiguous().numpy().tobytes(), check=True)
        return {"error": None}
    finally:
        if os.path.exists(source):
            os.remove(source)
        volume.commit()


@app.function(image=web_image, volumes={JOBS: volume}, schedule=modal.Period(hours=1))
def cleanup():
    volume.reload()
    for job_id in os.listdir(JOBS):
        folder = f"{JOBS}/{job_id}"
        if time.time() - os.path.getmtime(folder) > KEEP_SECONDS:
            shutil.rmtree(folder, ignore_errors=True)
            calls.pop(job_id, None)
            stages.pop(job_id, None)
    volume.commit()


@app.function(image=web_image, volumes={JOBS: volume}, max_containers=3,
              secrets=[modal.Secret.from_name("vocal-splitter")])
@modal.asgi_app()
def web():
    from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
    from fastapi.middleware.cors import CORSMiddleware

    api = FastAPI()
    api.add_middleware(
        CORSMiddleware,
        allow_origins=[os.environ.get("ALLOWED_ORIGIN", "*")],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["X-Passcode", "Content-Type"],
    )

    def check(x_passcode: str = Header(default="")):
        if not hmac.compare_digest(x_passcode.encode(), os.environ["APP_PASSCODE"].encode()):
            raise HTTPException(401, "Wrong passcode.")

    def valid(job_id: str) -> str:
        # Job ids are 32 hex characters; this also blocks path tricks.
        if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            raise HTTPException(404, "Unknown job.")
        return job_id

    @api.post("/jobs", dependencies=[Depends(check)])
    async def create(request: Request):
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_BYTES:
                raise HTTPException(413, "File is larger than 50 MB.")
        if not data:
            raise HTTPException(400, "Empty file.")
        job_id = uuid.uuid4().hex
        os.makedirs(f"{JOBS}/{job_id}")
        with open(f"{JOBS}/{job_id}/input.mp3", "wb") as f:
            f.write(data)
        volume.commit()
        stages[job_id] = "queued"
        calls[job_id] = separate.spawn(job_id).object_id
        return {"id": job_id}

    @api.get("/jobs/{job_id}", dependencies=[Depends(check)])
    def status(job_id: str):
        call_id = calls.get(valid(job_id))
        if not call_id:
            raise HTTPException(404, "Unknown job.")
        try:
            result = modal.FunctionCall.from_id(call_id).get(timeout=0)
        except modal.exception.FunctionTimeoutError:
            return {"stage": "failed", "error": "Processing took too long."}
        except (TimeoutError, modal.exception.TimeoutError):
            return {"stage": stages.get(job_id, "queued")}
        except Exception as exc:
            print(f"job {job_id} failed: {exc!r}")
            return {"stage": "failed", "error": "Separation failed. See the Modal logs."}
        if result["error"]:
            return {"stage": "failed", "error": result["error"]}
        return {"stage": "completed"}

    @api.get("/jobs/{job_id}/{stem}", dependencies=[Depends(check)])
    def download(job_id: str, stem: str):
        if stem not in ("vocals", "instrumental"):
            raise HTTPException(404, "Unknown track.")
        volume.reload()
        path = f"{JOBS}/{valid(job_id)}/{stem}.mp3"
        if not os.path.exists(path):
            raise HTTPException(404, "This result was already deleted.")
        with open(path, "rb") as f:
            return Response(f.read(), media_type="audio/mpeg")

    @api.delete("/jobs/{job_id}", dependencies=[Depends(check)])
    def delete(job_id: str):
        call_id = calls.pop(valid(job_id), None)
        if call_id:
            try:
                modal.FunctionCall.from_id(call_id).cancel()
            except Exception as exc:
                print(f"cancel {job_id}: {exc!r}")
        stages.pop(job_id, None)
        volume.reload()
        shutil.rmtree(f"{JOBS}/{job_id}", ignore_errors=True)
        volume.commit()
        return {"deleted": True}

    return api
