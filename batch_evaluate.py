import argparse
import csv
import json
from pathlib import Path

from evaluate_class import evaluate_pair


def discover_items(input_dir: Path):
    """Find matching .vtt/.mp4 pairs or standalone files in input_dir and subfolders."""
    items = []
    seen_stems = set()

    all_files = sorted(
        [p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".vtt", ".mp4"}]
    )

    for f in all_files:
        folder_label = None
        if f.parent != input_dir:
            folder_label = f.parent.name

        key = (str(f.parent), f.stem.lower())
        if key in seen_stems:
            continue
        seen_stems.add(key)

        vtt_candidate = f.with_suffix(".vtt")
        mp4_candidate = f.with_suffix(".mp4")

        items.append(
            {
                "id": f.stem,
                "folder_label": folder_label or "root",
                "vtt": vtt_candidate if vtt_candidate.exists() else None,
                "mp4": mp4_candidate if mp4_candidate.exists() else None,
            }
        )

    return items


def main():
    parser = argparse.ArgumentParser(description="Batch evaluate class recordings (.vtt / .mp4)")
    parser.add_argument("--input-dir", type=str, required=True, help="Folder containing class files")
    parser.add_argument("--out-csv", type=str, default="results.csv", help="Output CSV path")
    parser.add_argument("--out-json", type=str, default="results.json", help="Output JSON path")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"Folder not found: {input_dir}")
        return

    items = discover_items(input_dir)
    print(f"Classes found: {len(items)}")

    rows = []
    detailed = []

    for idx, item in enumerate(items, start=1):
        print(f"[{idx}/{len(items)}] Evaluating {item['id']} ({item['folder_label']})...")
        res = evaluate_pair(item["vtt"], item["mp4"])

        row = {
            "id": item["id"],
            "folder_label": item["folder_label"],
            "final_grade": res["final_grade"],
            "final_score": res["final_score"],
            "text_score": res["text_score"],
            "media_adjustment": res["media_adjustment"],
            "rapport": res["breakdown"].get("rapport", 0),
            "engagement": res["breakdown"].get("engagement", 0),
            "clarity": res["breakdown"].get("clarity", 0),
            "closure": res["breakdown"].get("closure", 0),
            "mode": res["mode"],
            "observations": " | ".join(res.get("observations", [])),
        }
        rows.append(row)
        detailed.append({"item": str(item), "result": res})

    if rows:
        with open(args.out_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(detailed, f, ensure_ascii=False, indent=2)

    print(f"\nDone! CSV: {args.out_csv} | JSON: {args.out_json}")


if __name__ == "__main__":
    main()