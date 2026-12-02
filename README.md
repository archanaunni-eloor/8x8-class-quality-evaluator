# 8×8 Class Quality Evaluator

A hybrid evaluation prototype for assessing online kids' class recordings (`Poor`, `Average`, `Good`, `Excellent`) using transcript rubric analysis, LLM evaluation (`openai/gpt-oss-120b` via Groq with rule-based fallback), speech-to-text fallback (Groq Whisper), and video/audio signal diagnostics (`OpenCV` and `FFmpeg`).

## Project Structure

- `app.py` — Streamlit web UI supporting `.vtt` only, `.mp4` only, or paired `.vtt` + `.mp4` uploads with live status updates.
- `evaluate_class.py` — Main orchestration pipeline combining transcript scoring, Whisper audio fallback, and media quality adjustments.
- `score_vtt.py` — VTT parser, objective metric extractor, rubric scorer, and calibration rules.
- `inspect_video.py` — Frame sampling (brightness, contrast, screen change, static frame ratio) and FFmpeg audio RMS/silence inspection.
- `batch_evaluate.py` — CLI batch processor exporting summary `results.csv` and detailed `results.json`.

## Setup

1. Install dependencies:
   ```bash
   pip install streamlit opencv-python numpy groq python-dotenv
Ensure ffmpeg is installed and available on your system PATH for audio extraction and inspection.

Create a .env file (do not commit this file to GitHub):
GROQ_API_KEY=your_groq_api_key_here

Usage
Streamlit Web App
Bash
streamlit run app.py
Single Recording CLI
Bash
python evaluate_class.py --vtt path/to/class.vtt --mp4 path/to/class.mp4
Batch CLI
Bash
python batch_evaluate.py --input-dir path/to/recordings --out-csv results.csv --out-json results.json
Notes & Limitations
Supports .vtt alone, .mp4 alone, or .vtt + .mp4 together.

When only .mp4 is supplied, audio extraction and Whisper transcription run synchronously inside the app; long recordings may take extra time or encounter API/timeout limits, and empty transcriptions can lower text-based signals.

Keep class recordings and student/participant data confidential; do not publish raw recordings or .env secrets to public repositories.