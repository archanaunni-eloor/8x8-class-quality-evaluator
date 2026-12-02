import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

try:
    from groq import Groq
except ImportError:
    Groq = None


RUBRIC_GUIDELINES = """
You are an AI evaluator assessing online kids' class recordings (8x8) from VTT transcripts.
You will be given objective transcript metrics (speaker count, question count, audio complaints,
abrupt revision flag) along with transcript excerpts.

CRITICAL RULES:
1. VTT transcripts are noisy auto-captions. Garbled/unintelligible words or weird spellings are
   speech-to-text artifacts—NEVER penalize clarity or engagement because of messy auto-caption text.
2. Trust the objective metrics:
   - High speaker count (>=5) + high questions (>=40) + zero audio complaints + non-abrupt opening
     is a strong indicator of a "Good" or "Excellent" interactive class (score 65-85).
   - Delayed start / jumping straight into revision without greeting + audio complaints ("louder",
     "not clear") is a strong indicator of a "Poor" or "Average" class (score 30-52).
3. Grade bands:
   - 80-100: Excellent
   - 60-79: Good
   - 40-59: Average
   - 0-39: Poor

Provide specific, concrete observations referencing timestamps/quotes from the transcript.
"""


def parse_vtt(vtt_path: Path):
    text = vtt_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\n\s*\n", text.strip())
    entries = []

    time_pattern = re.compile(
        r"(\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}\.\d{3})"
    )

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines or lines[0].startswith("WEBVTT"):
            continue

        time_match = None
        time_idx = -1
        for idx, line in enumerate(lines):
            m = time_pattern.search(line)
            if m:
                time_match = m
                time_idx = idx
                break

        if not time_match:
            continue

        spoken_lines = lines[time_idx + 1 :]
        full_utterance = " ".join(spoken_lines).strip()
        if not full_utterance:
            continue

        speaker = "Unknown"
        utterance = full_utterance
        if ":" in full_utterance:
            possible_speaker, rest = full_utterance.split(":", 1)
            if len(possible_speaker) <= 40 and not possible_speaker.lower().startswith("http"):
                speaker = possible_speaker.strip()
                utterance = rest.strip()

        entries.append(
            {
                "start": time_match.group(1),
                "end": time_match.group(2),
                "speaker": speaker,
                "text": utterance,
            }
        )

    return entries


def extract_stats(entries):
    total_lines = len(entries)
    speakers = sorted({e["speaker"] for e in entries if e["speaker"] != "Unknown"})
    question_entries = [e for e in entries if "?" in e["text"]]

    audio_complaint_patterns = [
        r"\bcan you be louder\b",
        r"\bbe louder\b",
        r"\ba little louder\b",
        r"\bcan'?t hear\b",
        r"\bcannot hear\b",
        r"\bnot audible\b",
        r"\baudio\b.*\b(problem|issue|bad|low|cut)\b",
        r"\bsay that again\b",
        r"\bplease repeat\b",
    ]
    audio_complaints = []
    for e in entries:
        low = e["text"].lower()
        if any(re.search(pat, low) for pat in audio_complaint_patterns):
            audio_complaints.append(f"{e['start']} -> \"{e['text']}\"")

    abrupt_revision_patterns = [
        r"\blast class\b",
        r"\bprevious class\b",
        r"\bremembered what we were doing\b",
        r"\bwhat we did in the last\b",
    ]
    opening_slice = entries[: min(20, total_lines)]
    opening_text = " ".join(e["text"] for e in opening_slice).lower()
    abrupt_revision = any(re.search(pat, opening_text) for pat in abrupt_revision_patterns)

    closing_slice = entries[max(0, total_lines - 25) :]
    closing_text = " ".join(e["text"] for e in closing_slice).lower()
    hw_keywords = ["homework", "hw", "assignment", "practice", "recap", "summary"]
    has_homework_mention = any(k in closing_text for k in hw_keywords)

    return {
        "total_lines": total_lines,
        "speaker_count": len(speakers),
        "speakers_sample": speakers[:10],
        "question_count": len(question_entries),
        "audio_complaints": audio_complaints,
        "abrupt_revision_in_opening": abrupt_revision,
        "has_homework_mention": has_homework_mention,
        "opening_lines": opening_slice[:12],
        "closing_lines": closing_slice[-12:],
    }


def score_rule_based(entries, stats):
    if not entries:
        return {
            "score": 0,
            "grade": "Poor",
            "mode": "rule-fallback",
            "breakdown": {"rapport": 0, "engagement": 0, "clarity": 0, "closure": 0},
            "observations": ["No dialogue lines found in the transcript."],
        }

    opening_text = " ".join(e["text"] for e in stats["opening_lines"]).lower()
    greetings = ["hello", "hi", "good evening", "good morning", "welcome", "how are you"]
    has_greeting = any(g in opening_text for g in greetings)

    rapport = 14 if has_greeting else 6
    if stats["speaker_count"] >= 2:
        rapport += 5
    if stats["abrupt_revision_in_opening"]:
        rapport -= 6
    rapport = max(0, min(25, rapport))

    q_count = stats["question_count"]
    if q_count >= 12 and stats["speaker_count"] >= 3:
        engagement = 26
    elif q_count >= 5:
        engagement = 18
    elif q_count >= 1:
        engagement = 12
    else:
        engagement = 6
    engagement = max(0, min(30, engagement))

    clarity = 25 - len(stats["audio_complaints"]) * 7
    clarity = max(5, min(25, clarity))

    closure = 12
    if stats["has_homework_mention"]:
        closure += 8
    closure = max(0, min(20, closure))

    total = max(0, min(100, rapport + engagement + clarity + closure))
    if total >= 80:
        grade = "Excellent"
    elif total >= 60:
        grade = "Good"
    elif total >= 40:
        grade = "Average"
    else:
        grade = "Poor"

    observations = [
        f"Speakers: {stats['speaker_count']} | Questions: {stats['question_count']} | Total lines: {stats['total_lines']}.",
        f"Opening style: {'Jumps straight into prior-class revision' if stats['abrupt_revision_in_opening'] else ('Warm greeting/rapport observed' if has_greeting else 'No clear opening greeting')}.",
        f"Audio/clarity complaints: {len(stats['audio_complaints'])}"
        + (f" ({'; '.join(stats['audio_complaints'][:3])})." if stats["audio_complaints"] else "."),
        f"Homework/recap cue near end: {'Detected' if stats['has_homework_mention'] else 'Not clearly detected'}.",
    ]

    return {
        "score": total,
        "grade": grade,
        "mode": "rule-fallback",
        "breakdown": {
            "rapport": rapport,
            "engagement": engagement,
            "clarity": clarity,
            "closure": closure,
        },
        "observations": observations,
    }


def score_with_groq(entries, stats):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or Groq is None:
        return None

    client = Groq(api_key=api_key)

    n = len(entries)
    opening_slice = entries[: min(20, n)]
    early_mid_start = n // 4
    early_mid_slice = entries[early_mid_start : min(n, early_mid_start + 25)]
    late_mid_start = (3 * n) // 4
    late_mid_slice = entries[late_mid_start : min(n, late_mid_start + 25)]
    closing_slice = entries[max(0, n - 25) :]

    def fmt(slice_entries):
        return "\n".join(
            f"[{e['start']}] {e['speaker']}: {e['text']}" for e in slice_entries
        )

    has_greeting = any(
        g in " ".join(e["text"] for e in opening_slice).lower()
        for g in ["hello", "hi", "good evening", "good morning", "welcome", "how are you"]
    )
    prompt = f"""
{RUBRIC_GUIDELINES}

Computed transcript stats (use these as strong anchors):
- Total lines: {stats['total_lines']}
- Unique speakers count: {stats['speaker_count']} (sample: {stats['speakers_sample']})
- Question utterances count: {stats['question_count']}
- Greeting detected in opening: {has_greeting}
- Abrupt revision / delay in opening: {stats['abrupt_revision_in_opening']}
- Explicit audio complaints count: {len(stats['audio_complaints'])} ({stats['audio_complaints']})
- Homework/recap keyword in closing: {stats['has_homework_mention']}

OPENING EXCERPT:
{fmt(opening_slice)}

EARLY-MIDDLE EXCERPT (~25%):
{fmt(early_mid_slice)}

LATE-MIDDLE EXCERPT (~75%):
{fmt(late_mid_slice)}

CLOSING EXCERPT:
{fmt(closing_slice)}

Respond ONLY with valid JSON in this exact structure:
{{
  "score": <integer 0-100>,
  "grade": "<Poor|Average|Good|Excellent>",
  "breakdown": {{
    "rapport": <integer 0-25>,
    "engagement": <integer 0-30>,
    "clarity": <integer 0-25>,
    "closure": <integer 0-20>
  }},
  "observations": [
    "<specific observation 1>",
    "<specific observation 2>",
    "<specific observation 3>"
  ]
}}
"""
    
    models_to_try = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ]

    for model_name in models_to_try:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            content = completion.choices[0].message.content
            data = json.loads(content)

            grade = data.get("grade", "Average")
            if grade not in {"Poor", "Average", "Good", "Excellent"}:
                grade = "Average"

            score = int(data.get("score", 50))
            score = max(0, min(100, score))

            breakdown = data.get("breakdown", {})
            observations = data.get("observations", [])
            if not isinstance(observations, list) or not observations:
                observations = ["Groq evaluation completed."]

            # Post-calibration so weak signals (late start/revision + audio complaints) don't inflate to Good/Excellent
            if stats["abrupt_revision_in_opening"] and len(stats["audio_complaints"]) > 0:
                score = min(score, 48)
            elif len(stats["audio_complaints"]) >= 2:
                score = min(score, 52)

            if score >= 80:
                grade = "Excellent"
            elif score >= 60:
                grade = "Good"
            elif score >= 40:
                grade = "Average"
            else:
                grade = "Poor"

            return {
                "score": score,
                "grade": grade,
                "mode": f"groq:{model_name}",
                "breakdown": {
                    "rapport": int(breakdown.get("rapport", 0)),
                    "engagement": int(breakdown.get("engagement", 0)),
                    "clarity": int(breakdown.get("clarity", 0)),
                    "closure": int(breakdown.get("closure", 0)),
                },
                "observations": [str(o) for o in observations],
            }
        except Exception:
            continue

    return None


def score_transcript(entries):
    stats = extract_stats(entries)
    groq_result = score_with_groq(entries, stats)
    if groq_result is not None:
        return groq_result
    return score_rule_based(entries, stats)


def main():
    if len(sys.argv) < 2:
        print("Usage: python score_vtt.py <path_to_file.vtt>")
        sys.exit(1)

    vtt_path = Path(sys.argv[1])
    if not vtt_path.exists():
        print(f"File not found: {vtt_path}")
        sys.exit(1)

    entries = parse_vtt(vtt_path)
    result = score_transcript(entries)

    print(f"\nFile: {vtt_path.name}")
    print(f"Grade: {result['grade']} ({result['score']}/100) [{result['mode']}]")
    print("Score Breakdown:", result["breakdown"])
    print("Key Observations:")
    for obs in result["observations"]:
        print(f"  - {obs}")


if __name__ == "__main__":
    main()