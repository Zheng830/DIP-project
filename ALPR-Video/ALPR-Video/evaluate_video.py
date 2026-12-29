import sys
from pathlib import Path
from modules.video_processing import process_video
from modules import image_pattern_recognition as recognition

# Ground truth plates from video_2026-12-30_00-52-37.mp4 (9 vehicles in order)
GROUND_TRUTH = [
    ("AHY2633", "00:00"),
    ("PSE4061", "00:03"),
    ("QAA3758Q", "00:06"),
    ("WVL9535", "00:10"),
    ("WWJ9398", "00:14"),
    ("NBM1844", "00:18"),
    ("TDC5909", "00:22"),
    ("MBP2911", "00:25"),
    ("BLM7205", "00:29"),
]


def normalize(text):
    return "".join(ch for ch in text.upper() if ch.isalnum())


def evaluate_mode(video_path: Path, mode: str):
    # Skip PNG base64 encoding since we only need metrics
    result = process_video(video_path, mode, encode=lambda _img: "")
    plates = result["plates"]

    pred_norms = [normalize(p["plate"]) for p in plates]
    gt_norms = [g[0] for g in GROUND_TRUTH]

    # Exact match tracking (1-to-1 greedy)
    matched_gt = set()
    exact_matches = 0
    total_chars = sum(len(g) for g in gt_norms)
    total_errors = 0

    rows = []
    for gt_plate, approx_ts in GROUND_TRUTH:
        # Find best predicted match by minimum edit distance
        best_idx = None
        best_dist = None
        for idx, p in enumerate(plates):
            if idx in matched_gt:
                continue
            pred_norm = normalize(p["plate"])
            dist = recognition.edit_distance(gt_plate, pred_norm)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_idx = idx

        if best_idx is not None and best_dist <= max(2, len(gt_plate) // 2):
            matched_gt.add(best_idx)
            p = plates[best_idx]
            pred_norm = normalize(p["plate"])
            is_exact = pred_norm == gt_plate
            if is_exact:
                exact_matches += 1
            total_errors += best_dist
            rows.append((
                gt_plate, approx_ts, p["plate"], f"{p['confidence']*100:.1f}%",
                p["votes"], f"{p['time']}s", "EXACT" if is_exact else f"PARTIAL (ed={best_dist})"
            ))
        else:
            total_errors += len(gt_plate)
            rows.append((gt_plate, approx_ts, "-", "-", 0, "-", "MISSED"))

    # Any extra unmatched predictions (false positives)
    fp_plates = [plates[i] for i in range(len(plates)) if i not in matched_gt]

    n_pred = len(plates)
    n_gt = len(gt_norms)
    avg_conf = (sum(p["confidence"] for p in plates) / n_pred * 100) if n_pred else 0.0
    precision = (exact_matches / n_pred * 100) if n_pred else 0.0
    recall = (exact_matches / n_gt * 100) if n_gt else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    char_acc = max(0.0, (1.0 - total_errors / total_chars) * 100) if total_chars else 0.0

    print(f"\n{'=' * 72}")
    print(f"MODE: {mode.upper()}")
    print(f"{'=' * 72}")
    print(f"Processed Frames : {result['frames']}")
    print(f"Processing Time  : {result['seconds']:.2f} s  (GUI Target <= 60s: {'PASS' if result['seconds'] <= 60 else 'MISS'})")
    print(f"Unique Plates    : {n_pred} / {n_gt}  (GUI Target == {n_gt}: {'PASS' if n_pred == n_gt else 'MISS'})")
    print(f"Avg Confidence   : {avg_conf:.1f}%  (GUI Target >= 80%: {'PASS' if n_pred > 0 and avg_conf >= 80 else 'MISS'})")
    print(f"Exact Matches    : {exact_matches} / {n_gt}")
    print(f"Precision        : {precision:.1f}%")
    print(f"Recall           : {recall:.1f}%")
    print(f"F1-Score         : {f1:.1f}%")
    print(f"Character Acc    : {char_acc:.1f}%  (total edit distance = {total_errors} / {total_chars} chars)")
    print("-" * 72)
    print(f"{'GT Plate':<10} {'GT Time':<8} {'Predicted':<12} {'Conf':<8} {'Votes':<6} {'Frame':<7} {'Status'}")
    print("-" * 72)
    for r in rows:
        print(f"{r[0]:<10} {r[1]:<8} {r[2]:<12} {r[3]:<8} {r[4]:<6} {r[5]:<7} {r[6]}")

    if fp_plates:
        print("\nExtra / False Positive Detections:")
        for p in fp_plates:
            print(f"  - {p['plate']}  (Conf: {p['confidence']*100:.1f}%, Votes: {p['votes']}, Frame: {p['time']}s)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluate_video.py <path_to_video_2026-12-30_00-52-37.mp4>")
        sys.exit(1)
    video_path = Path(sys.argv[1])
    if not video_path.exists():
        print(f"File not found: {video_path}")
        sys.exit(1)
    for mode in ("standard", "advanced"):
        evaluate_mode(video_path, mode)
