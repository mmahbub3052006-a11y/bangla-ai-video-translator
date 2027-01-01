import asyncio
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import edge_tts
from deep_translator import GoogleTranslator
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from faster_whisper import WhisperModel
from pydub import AudioSegment
from starlette.background import BackgroundTask
from starlette.staticfiles import StaticFiles

BASE = Path(__file__).parent
UPLOADS = BASE / "uploads"
OUTPUTS = BASE / "outputs"
UPLOADS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

app = FastAPI(title="Bangla AI Video Translator")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

# Bengali voice supplied by Microsoft Edge TTS. This is a standard synthetic
# Bengali voice, NOT the original speaker's cloned voice.
BENGALI_VOICE = os.getenv("BENGALI_TTS_VOICE", "bn-BD-NabanitaNeural")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
_model = None

def get_model():
    global _model
    if _model is None:
        # CPU mode works on ordinary servers; set WHISPER_DEVICE=cuda on a
        # properly configured NVIDIA server if desired.
        _model = WhisperModel(
            WHISPER_MODEL,
            device=os.getenv("WHISPER_DEVICE", "cpu"),
            compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8")
        )
    return _model

def run_ffmpeg(args):
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError((proc.stderr or "FFmpeg failed")[-2500:])

def srt_time(seconds):
    ms = max(0, int(seconds * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

async def make_tts(text, output_path):
    communicate = edge_tts.Communicate(text, BENGALI_VOICE)
    await communicate.save(str(output_path))

def translate_text(text, source_language):
    source = None if source_language == "auto" else source_language
    return GoogleTranslator(source=source or "auto", target="bn").translate(text)

async def process_video(input_path, output_path, subtitle_path, source_language, mode):
    work = Path(tempfile.mkdtemp(prefix="bangla_video_"))
    try:
        audio_path = work / "source.wav"
        run_ffmpeg([
            "ffmpeg", "-y", "-i", str(input_path), "-vn",
            "-ac", "1", "-ar", "16000", str(audio_path)
        ])

        model = get_model()
        segments, info = model.transcribe(str(audio_path), beam_size=5, vad_filter=True)
        segments = list(segments)
        if not segments:
            raise RuntimeError("ভিডিওতে শনাক্তযোগ্য কথা পাওয়া যায়নি।")

        translated = []
        for seg in segments:
            original = seg.text.strip()
            if not original:
                continue
            bn = await asyncio.to_thread(translate_text, original, source_language)
            translated.append((float(seg.start), float(seg.end), bn))

        if not translated:
            raise RuntimeError("অনুবাদের জন্য কোনো বাক্য পাওয়া যায়নি।")

        srt_lines = []
        for i, (start, end, text) in enumerate(translated, 1):
            srt_lines.extend([
                str(i),
                f"{srt_time(start)} --> {srt_time(end)}",
                text,
                ""
            ])
        subtitle_path.write_text("\n".join(srt_lines), encoding="utf-8-sig")

        if mode == "subtitle":
            # Keep original audio and attach Bengali subtitles as a selectable
            # subtitle track in the MP4 container.
            run_ffmpeg([
                "ffmpeg", "-y", "-i", str(input_path), "-i", str(subtitle_path),
                "-map", "0:v?", "-map", "0:a?", "-map", "1:0",
                "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text",
                "-metadata:s:s:0", "language=ben", str(output_path)
            ])
            return

        # Build a timeline using each source segment's start time. TTS clips
        # are placed at those timestamps; long clips are sped up modestly to
        # fit their source interval, and otherwise are allowed to overlap less
        # by trimming to the next segment's start.
        duration_ms = int(AudioSegment.from_file(audio_path).duration_seconds * 1000) + 1000
        timeline = AudioSegment.silent(duration=duration_ms, frame_rate=24000).set_channels(1)
        for i, (start, end, text) in enumerate(translated):
            clip_path = work / f"tts_{i}.mp3"
            await make_tts(text, clip_path)
            clip = AudioSegment.from_file(clip_path).set_frame_rate(24000).set_channels(1)
            slot_ms = max(500, int((end - start) * 1000))
            if clip.duration_seconds * 1000 > slot_ms * 1.35:
                # Mild time compression only; very long translations may still
                # run into the next phrase, so users should review the result.
                ratio = min(1.8, (clip.duration_seconds * 1000) / slot_ms)
                clip = clip.speedup(playback_speed=ratio)
            pos = max(0, int(start * 1000))
            if pos + len(clip) > len(timeline):
                clip = clip[:max(0, len(timeline) - pos)]
            if len(clip):
                timeline = timeline.overlay(clip, position=pos)

        dubbed_wav = work / "dubbed.wav"
        timeline.export(dubbed_wav, format="wav")

        if mode == "audio":
            run_ffmpeg([
                "ffmpeg", "-y", "-i", str(input_path), "-i", str(dubbed_wav),
                "-map", "0:v?", "-map", "1:a:0", "-c:v", "copy",
                "-c:a", "aac", "-shortest", str(output_path)
            ])
        else:
            run_ffmpeg([
                "ffmpeg", "-y", "-i", str(input_path), "-i", str(dubbed_wav),
                "-i", str(subtitle_path),
                "-map", "0:v?", "-map", "1:a:0", "-map", "2:0",
                "-c:v", "copy", "-c:a", "aac", "-c:s", "mov_text",
                "-metadata:s:s:0", "language=ben", "-shortest", str(output_path)
            ])
    finally:
        shutil.rmtree(work, ignore_errors=True)

@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")

@app.post("/translate")
async def translate(
    video: UploadFile = File(...),
    source_language: str = Form("auto"),
    mode: str = Form("both")
):
    suffix = Path(video.filename or "video.mp4").suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}:
        return JSONResponse({"message": "সমর্থিত ভিডিও ফাইল নির্বাচন করুন (MP4, MOV, MKV, WEBM, AVI)।"}, status_code=400)

    job_id = uuid.uuid4().hex
    input_path = UPLOADS / f"{job_id}{suffix}"
    output_path = OUTPUTS / f"{job_id}_bangla.mp4"
    subtitle_path = OUTPUTS / f"{job_id}_bangla.srt"
    with input_path.open("wb") as out:
        shutil.copyfileobj(video.file, out)

    try:
        await process_video(input_path, output_path, subtitle_path, source_language, mode)
    except Exception as exc:
        input_path.unlink(missing_ok=True)
        return JSONResponse({
            "message": "প্রক্রিয়াকরণ সম্পন্ন হয়নি: " + str(exc) +
            "\nসার্ভারে FFmpeg ইনস্টল আছে এবং Python dependencies ঠিকমতো বসেছে কি না দেখুন।"
        }, status_code=500)
    finally:
        input_path.unlink(missing_ok=True)

    return {
        "ok": True,
        "message": "বাংলা ভিডিও তৈরি হয়েছে। নিচের লিংক থেকে MP4 ও SRT নিন।",
        "video_url": f"/download/{output_path.name}",
        "subtitle_url": f"/download/{subtitle_path.name}"
    }

@app.get("/download/{filename}")
def download(filename: str):
    safe = Path(filename).name
    path = OUTPUTS / safe
    if not path.exists():
        return JSONResponse({"message": "ফাইল পাওয়া যায়নি।"}, status_code=404)
    return FileResponse(path, filename=safe)
