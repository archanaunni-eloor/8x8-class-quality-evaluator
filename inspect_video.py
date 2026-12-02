import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np


def inspect_mp4(video_path: Path, sample_count: int = 40):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Could not open video file: {video_path}"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_sec = (total_frames / fps) if fps > 0 else 0.0

    if total_frames <= 0:
        cap.release()
        return {"error": "No video frames found."}

    sample_indices = np.linspace(
        0, total_frames - 1, num=min(sample_count, total_frames), dtype=int
    )

    dark_frames = 0
    low_contrast_frames = 0
    static_transitions = 0
    total_transitions = 0
    brightness_values = []
    diff_values = []
    prev_small = None
    sampled = 0

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        sampled += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_bright = float(np.mean(gray))
        std_contrast = float(np.std(gray))
        brightness_values.append(mean_bright)

        if mean_bright < 18.0:
            dark_frames += 1
        if std_contrast < 10.0:
            low_contrast_frames += 1

        small = cv2.resize(gray, (160, 90))
        if prev_small is not None:
            diff = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
            diff_values.append(diff)
            total_transitions += 1
            if diff < 1.5:
                static_transitions += 1
        prev_small = small

    cap.release()

    mins = int(duration_sec // 60)
    secs = int(duration_sec % 60)

    dark_ratio = (dark_frames / sampled) if sampled else 0.0
    low_contrast_ratio = (low_contrast_frames / sampled) if sampled else 0.0
    static_ratio = (static_transitions / total_transitions) if total_transitions else 0.0
    avg_diff = float(np.mean(diff_values)) if diff_values else 0.0

    # Heuristic signal for camera off / blank / prolonged freeze
    possible_camera_off_or_freeze = (dark_ratio > 0.25) or (low_contrast_ratio > 0.25) or (static_ratio > 0.70)

    audio_stats = inspect_audio_samples(video_path, duration_sec)

    result = {
        "file": video_path.name,
        "resolution": f"{width}x{height}",
        "fps": round(fps, 2),
        "duration": f"{mins}m {secs}s",
        "sampled_frames": sampled,
        "avg_brightness": round(float(np.mean(brightness_values)), 1) if brightness_values else 0.0,
        "dark_frame_ratio": round(dark_ratio, 2),
        "low_contrast_ratio": round(low_contrast_ratio, 2),
        "screen_change_avg_diff": round(avg_diff, 2),
        "static_frame_ratio": round(static_ratio, 2),
        "possible_camera_off_or_freeze": possible_camera_off_or_freeze,
    }
    result.update(audio_stats)
    return result


def inspect_audio_samples(video_path: Path, duration_sec: float):
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path or duration_sec <= 0:
        return {"audio_status": "ffmpeg unavailable"}

    starts = [
        max(0.0, duration_sec * 0.05),
        max(0.0, duration_sec * 0.50),
        max(0.0, duration_sec * 0.85),
    ]

    rms_values = []
    silent_chunks = 0
    total_chunks = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, st in enumerate(starts):
            wav_path = Path(tmpdir) / f"clip_{i}.wav"
            cmd = [
                ffmpeg_path,
                "-y",
                "-ss",
                f"{st:.1f}",
                "-t",
                "20",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(wav_path),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if proc.returncode != 0 or not wav_path.exists():
                continue

            try:
                with wave.open(str(wav_path), "rb") as wf:
                    sr = wf.getframerate()
                    raw = wf.readframes(wf.getnframes())
                if not raw:
                    continue
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                chunk_size = max(1, sr // 2)
                for j in range(0, len(samples) - chunk_size + 1, chunk_size):
                    chunk = samples[j : j + chunk_size]
                    rms = float(np.sqrt(np.mean(chunk**2)))
                    rms_values.append(rms)
                    total_chunks += 1
                    if rms < 0.004:
                        silent_chunks += 1
            except Exception:
                continue

    if not rms_values:
        return {"audio_status": "Audio track not found or unreadable"}

    avg_rms = float(np.mean(rms_values))
    silence_ratio = (silent_chunks / total_chunks) if total_chunks else 0.0

    return {
        "audio_avg_rms": round(avg_rms, 4),
        "audio_silence_ratio": round(silence_ratio, 2),
        "audio_low_volume_flag": avg_rms < 0.006,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python inspect_video.py <path_to_video.mp4>")
        sys.exit(1)

    video_path = Path(sys.argv[1])
    if not video_path.exists():
        print(f"File not found: {video_path}")
        sys.exit(1)

    info = inspect_mp4(video_path)
    print(f"\nVideo File: {info.get('file')}")
    for k, v in info.items():
        if k != "file":
            print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()