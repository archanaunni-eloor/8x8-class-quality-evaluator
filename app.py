import tempfile
from pathlib import Path

import streamlit as st

from evaluate_class import evaluate_pair

st.set_page_config(page_title="8x8 Class Quality Evaluator", page_icon="🎓", layout="wide")

st.title("🎓 8×8 Class Quality Evaluator")
st.caption("Hybrid AI + Audio/Video + Transcript Rubric Assessment (Poor / Average / Good / Excellent)")

col1, col2 = st.columns(2)
with col1:
    vtt_file = st.file_uploader(
        "Upload Transcript (.vtt) — Optional if .mp4 is uploaded",
        type=["vtt"],
    )
with col2:
    mp4_file = st.file_uploader(
        "Upload Class Recording (.mp4) — Optional if .vtt is uploaded",
        type=["mp4"],
    )

if st.button("Evaluate Class", type="primary"):
    if not vtt_file and not mp4_file:
        st.warning("Please upload at least a `.vtt` file or an `.mp4` file.")
    else:
        status_box = st.empty()

        def update_status(msg: str):
            status_box.info(f"⏳ {msg}")

        with tempfile.TemporaryDirectory() as tmpdir:
            vtt_path = None
            mp4_path = None

            if vtt_file is not None:
                vtt_path = Path(tmpdir) / vtt_file.name
                vtt_path.write_bytes(vtt_file.getvalue())

            if mp4_file is not None:
                mp4_path = Path(tmpdir) / mp4_file.name
                mp4_path.write_bytes(mp4_file.getvalue())

            res = evaluate_pair(vtt_path, mp4_path, status_cb=update_status)

        status_box.empty()

        st.divider()

        if res.get("transcript_status") == "empty_or_failed":
            st.warning(
                "**Empty Transcript Limitation (.mp4-only):** No `.vtt` transcript was supplied and audio "
                "transcription produced no transcript text. Because rubric/dialogue signals are missing, "
                "the text score reflects an empty transcript—check **Audio & Video Signals** below for "
                "visual/audio diagnostics (or upload a paired `.vtt` file for full rubric scoring)."
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Grade", res["final_grade"])
        m2.metric("Final Score", f"{res['final_score']} / 100")
        m3.metric("Text Score", res["text_score"])
        m4.metric("Media Adjustment", f"{res['media_adjustment']:+d}")

        st.subheader("Rubric Breakdown")
        st.json(res["breakdown"])

        st.subheader("Key Observations")
        for obs in res["observations"]:
            st.write(f"- {obs}")

        if res.get("media_notes"):
            st.subheader("Audio & Video Signals")
            for note in res["media_notes"]:
                st.write(f"- {note}")

        if res.get("media_info"):
            with st.expander("Detailed Media Diagnostics"):
                st.json(res["media_info"])