import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from inspect_video import inspect_mp4
from score_vtt import parse_vtt, score_transcript

load_dotenv()

try:
    from groq import Groq
except ImportError:
    Groq = None

CHUNK_SECONDS = 600

EMPTY_TRANSCRIPT_MP4_NOTE = (
    "Note: No .vtt transcript was provided and audio speech-to-text returned an empty transcript "
    "(due to extraction/transcription limits or silence). Text/rubric scores reflect an empty "
    "transcript and may under-score the class; rely on Audio & Video Signals for media diagnostics."
)


def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def transcribe_with_groq(mp4_path: Path, status_cb=None) -> str:
    """Fallback speech-to-text using chunked Groq Whisper when no VTT is provided."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or Groq is None:
        return ""

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return ""

    client = Groq(api_key=api_key, timeout=60.0)
    vtt_blocks = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        chunk_pattern = str(tmp_path / "chunk_%03d.mp3")

        if status_cb:
            status_cb("Extracting and splitting audio into 10-minute chunks...")

        cmd = [
            ffmpeg_path,
            "-y",
            "-nostdin",
            "-i",
            str(mp4_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-q:a",
            "6",
            "-f",
            "segment",
            "-segment_time",
            str(CHUNK_SECONDS),
            chunk_pattern,
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=300,
            )
        except subprocess.TimeoutExpired:
            return ""

        chunks = sorted(tmp_path.glob("chunk_*.mp3"))
        if proc.returncode != 0 or not chunks:
            return ""

        for idx, chunk_file in enumerate(chunks):
            offset_sec = idx * CHUNK_SECONDS
            if status_cb:
                status_cb(f"Transcribing audio chunk {idx + 1}/{len(chunks)} with Whisper...")

            for model_name in ["whisper-large-v3-turbo", "whisper-large-v3"]:
                try:
                    with open(chunk_file, "rb") as audio_file:
                        tr = client.audio.transcriptions.create(
                            file=(chunk_file.name, audio_file.read()),
                            model=model_name,
                            response_format="verbose_json",
                        )

                    segments = getattr(tr, "segments", None) or []
                    if segments:
                        for seg in segments:
                            start_s = offset_sec + float(getattr(seg, "start", 0.0))
                            end_s = offset_sec + float(getattr(seg, "end", 0.0))
                            if end_s <= start_s:
                                end_s = start_s + 2.0
                            txt = str(getattr(seg, "text", "")).strip()
                            if txt:
                                vtt_blocks.append(
                                    f"{_fmt_ts(start_s)} --> {_fmt_ts(end_s)}\nSpeaker: {txt}\n"
                                )
                        break

                    text_out = (getattr(tr, "text", "") or "").strip()
                    if text_out:
                        vtt_blocks.append(
                            f"{_fmt_ts(offset_sec)} --> {_fmt_ts(offset_sec + 10.0)}\nSpeaker: {text_out}\n"
                        )
                        break
                except Exception:
                    continue

    return "\n".join(vtt_blocks)


def combine_evaluation(
    vtt_result: dict,
    media_info: dict | None,
    transcript_status: str = "provided",
) -> dict:
    score = int(vtt_result["score"])
    media_notes = []
    adjustment = 0

    if media_info and "error" not in media_info:
        dark_ratio = float(media_info.get("dark_frame_ratio", 0.0))
        low_contrast = float(media_info.get("low_contrast_ratio", 0.0))
        screen_diff = float(media_info.get("screen_change_avg_diff", 0.0))
        static_ratio = float(media_info.get("static_frame_ratio", 0.0))
        cam_off_or_freeze = bool(media_info.get("possible_camera_off_or_freeze", False))
        rms = media_info.get("audio_avg_rms")
        silence = media_info.get("audio_silence_ratio")

        if dark_ratio > 0.35:
            adjustment -= 6
            media_notes.append(f"High proportion of dark or blank frames ({int(dark_ratio*100)}%).")

        if cam_off_or_freeze:
            adjustment -= 6
            media_notes.append(
                f"Possible camera-off or frozen screen (static frames: {int(static_ratio*100)}%, screen change: {screen_diff})."
            )
        elif dark_ratio == 0.0 and low_contrast == 0.0:
            media_notes.append(
                f"Video feed is active and consistent ({media_info.get('resolution')}, {media_info.get('duration')}, screen change: {screen_diff}, static frames: {int(static_ratio*100)}%)."
            )

        if isinstance(rms, (int, float)) and isinstance(silence, (int, float)):
            if rms < 0.005 and silence > 0.85:
                adjustment -= 5
                media_notes.append(
                    f"Audio volume is very low (RMS: {rms}, silence: {int(silence*100)}%)."
                )
            else:
                media_notes.append(
                    f"Audio level: average RMS {rms}, silence {int(silence*100)}%."
                )

    final_score = max(0, min(100, score + adjustment))
    if final_score >= 80:
        grade = "Excellent"
    elif final_score >= 60:
        grade = "Good"
    elif final_score >= 40:
        grade = "Average"
    else:
        grade = "Poor"

    observations = list(vtt_result.get("observations", []))
    if transcript_status == "empty_or_failed":
        observations.insert(0, EMPTY_TRANSCRIPT_MP4_NOTE)

    return {
        "final_score": final_score,
        "final_grade": grade,
        "text_score": score,
        "media_adjustment": adjustment,
        "mode": vtt_result.get("mode", "hybrid"),
        "transcript_status": transcript_status,
        "breakdown": vtt_result.get("breakdown", {}),
        "observations": observations,
        "media_notes": media_notes,
        "media_info": media_info,
    }


def evaluate_pair(vtt_path: Path | None, mp4_path: Path | None, status_cb=None) -> dict:
    entries = []
    has_vtt = bool(vtt_path and vtt_path.exists())
    has_mp4 = bool(mp4_path and mp4_path.exists())
    transcript_status = "empty_or_failed"

    if has_vtt:
        if status_cb:
            status_cb("Parsing transcript (.vtt)...")
        entries = parse_vtt(vtt_path)
        transcript_status = "provided" if entries else "empty_vtt"
    elif has_mp4:
        vtt_text = transcribe_with_groq(mp4_path, status_cb=status_cb)
        if vtt_text:
            tmp_vtt = Path(os.getenv("TEMP", ".")) / f"{mp4_path.stem}_whisper.vtt"
            tmp_vtt.write_text(vtt_text, encoding="utf-8")
            entries = parse_vtt(tmp_vtt)
        transcript_status = "whisper_transcribed" if entries else "empty_or_failed"

    if status_cb:
        status_cb("Scoring transcript & rubric...")
    vtt_result = score_transcript(entries)

    media_info = None
    if has_mp4:
        if status_cb:
            status_cb("Inspecting video frames and audio levels...")
        media_info = inspect_mp4(mp4_path)

    return combine_evaluation(vtt_result, media_info, transcript_status=transcript_status)


def main():
    parser = argparse.ArgumentParser(description="Hybrid Class Evaluator (VTT + MP4)")
    parser.add_argument("--vtt", type=str, default=None, help="Path to .vtt transcript")
    parser.add_argument("--mp4", type=str, default=None, help="Path to .mp4 recording")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()

    vtt_path = Path(args.vtt) if args.vtt else None
    mp4_path = Path(args.mp4) if args.mp4 else None

    if not vtt_path and not mp4_path:
        print("Usage: python evaluate_class.py --vtt <file.vtt> --mp4 <file.mp4>")
        sys.exit(1)

    res = evaluate_pair(vtt_path, mp4_path)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    print("\n=== Final Evaluation ===")
    print(f"Grade & Score: {res['final_grade']} ({res['final_score']}/100) [Text: {res['text_score']}, Media Adj: {res['media_adjustment']:+d}] [{res['mode']}]")
    print(f"Transcript Status: {res.get('transcript_status', 'unknown')}")
    print("Score Breakdown:", res["breakdown"])

    print("\nKey Observations (Transcript/Rubric):")
    for obs in res["observations"]:
        print(f"  - {obs}")

    if res["media_notes"]:
        print("\nAudio & Video Observations:")
        for mn in res["media_notes"]:
            print(f"  - {mn}")


if __name__ == "__main__":
    main()