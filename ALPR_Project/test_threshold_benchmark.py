"""Threshold subsets, staged search and optional segmentation regression tests."""
import argparse
from collections import Counter
import hashlib
from unittest.mock import patch
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from modules import recognition_search as search
from modules.recognition_search import iter_recognition_candidates

ROOT = Path(__file__).resolve().parent
DATASET = ['car01.jpg', 'car02.JPG', 'car03.jpg', 'car04.JPG', 'car05.JPG']
CONFIGS = {
    'Full Search': None,
    'Test A': {
        'Global': {'T=100', 'T=128', 'T=160', 'T=180', 'T=200', 'T=220', 'T=230'},
        'Adaptive': {'Block=21,C=-5', 'Block=21,C=-10', 'Block=21,C=-15',
                     'Block=21,C=-20', 'Block=31,C=-10', 'Block=31,C=-15',
                     'Block=41,C=-10'},
    },
    'Test B': {
        'Global': {'T=128', 'T=180', 'T=200', 'T=220', 'T=230'},
        'Adaptive': {'Block=21,C=-5', 'Block=21,C=-10', 'Block=31,C=-15'},
    },
}


def allowed_result(result, configuration):
    if configuration is None:
        return True
    method = result['threshold_method']
    parameters = ''.join(str(result['threshold_parameters']).split())
    return method == 'Otsu' or parameters in configuration.get(method, set())


def same_result(a, b):
    if a is None or b is None:
        return a is None and b is None
    return (
        np.array_equal(a['plate_candidate']['box'], b['plate_candidate']['box'])
        and np.array_equal(a['plate_image'], b['plate_image'])
        and np.array_equal(a['binary_image'], b['binary_image'])
        and len(a['characters']) == len(b['characters'])
        and all(np.array_equal(x, y) for x, y in zip(a['characters'], b['characters']))
    )


def fit_image(image, width, height):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                         interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    rh, rw = resized.shape[:2]
    y, x = (height - rh) // 2, (width - rw) // 2
    canvas[y:y+rh, x:x+rw] = resized
    return canvas


def create_panel(filename, name, result):
    panel = np.full((175, 1100, 3), 35, dtype=np.uint8)
    title = f'{filename} | {name} | No valid result'
    if result is not None:
        chars = result['characters']
        title = f'{filename} | {name} | Score={result["segmentation_score"]:.2f} | Count={len(chars)}'
        panel[40:100, 10:350] = fit_image(result['plate_image'], 340, 60)
        panel[105:165, 10:350] = fit_image(result['binary_image'], 340, 60)
        if chars:
            cell = min(100, 730 // len(chars))
            if cell > 4:
                for i, char in enumerate(chars):
                    x = 360 + i * cell
                    panel[40:165, x:x+cell-4] = fit_image(char, cell-4, 125)
    cv2.putText(panel, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return panel


def main():
    totals = {name: {'valid': 0, 'same': 0} for name in CONFIGS}
    panels = []
    tested = 0
    experiment_start = perf_counter()
    print('========== THRESHOLD SEARCH BENCHMARK ==========')
    for filename in DATASET:
        print(f'\nTesting: {filename}', flush=True)
        image = cv2.imread(str(ROOT / 'dataset' / filename))
        if image is None:
            print('Unable to load image. Skipped.')
            continue
        tested += 1
        best = dict.fromkeys(CONFIGS)
        counts = dict.fromkeys(CONFIGS, 0)
        start = perf_counter()
        for result in iter_recognition_candidates(image, min_area_ratio=0.0004):
            for name, config in CONFIGS.items():
                if not allowed_result(result, config):
                    continue
                counts[name] += 1
                if best[name] is None or result['segmentation_score'] > best[name]['segmentation_score']:
                    best[name] = result
        print(f'Shared Experiment Time: {perf_counter() - start:.4f} seconds')
        changed = []
        for name, result in best.items():
            same = same_result(best['Full Search'], result)
            totals[name]['valid'] += counts[name]
            totals[name]['same'] += int(same)
            print(f'\nConfiguration: {name}')
            print(f'Valid Results: {counts[name]}')
            if result is None:
                print('No valid result.')
            else:
                for label, key in [('Enhancement', 'enhancement_profile'), ('Canny', 'canny_parameters'),
                                   ('Closing', 'kernel_size'), ('Threshold Method', 'threshold_method'),
                                   ('Threshold Parameters', 'threshold_parameters'), ('Character Count', 'character_count'),
                                   ('Segmentation Score', 'segmentation_score')]:
                    print(f'{label}: {result[key]}')
            print(f'Same Result: {same}')
            if name != 'Full Search' and not same:
                changed.append(create_panel(filename, name, result))
        if changed:
            panels.append(create_panel(filename, 'Full Search', best['Full Search']))
            panels.extend(changed)
    print('\n========== FINAL THRESHOLD SUMMARY ==========')
    print(f'{"Configuration":<16}{"Thresholds":>12}{"Reduction %":>14}{"Valid Results":>16}{"Same Results":>16}')
    for name, config in CONFIGS.items():
        n = 27 if config is None else 1 + sum(map(len, config.values()))
        same_text = f'{totals[name]["same"]}/{tested}'
        print(f'{name:<16}{n:>12}{(1-n/27)*100:>14.2f}{totals[name]["valid"]:>16}{same_text:>16}')
    print(f'\nTotal Shared Experiment Time: {perf_counter()-experiment_start:.4f} seconds')
    if tested == 0:
        print('No dataset images were tested.')
    elif panels:
        cv2.namedWindow('Changed Threshold Results', cv2.WINDOW_NORMAL)
        for start in range(0, len(panels), 5):
            cv2.imshow('Changed Threshold Results', np.vstack(panels[start:start+5]))
            if cv2.waitKey(0) == 27:
                break
        cv2.destroyAllWindows()
    else:
        print('All configurations preserved the baseline results for the tested images.')
    print('Benchmark Completed.')


def _array_digest(array):
    return (array.shape, array.dtype.str, hashlib.sha256(array.tobytes()).digest())


def candidate_identity(result):
    """Include the pixels and every occurrence's localization parameters."""
    plate = result["plate_candidate"]
    metadata = (
        result["enhancement_profile"], result["gaussian_kernel"],
        result["gaussian_sigma"], result["unsharp_amount"], result["hsv_equalization"],
        result["canny_parameters"], result["kernel_size"],
        plate["rect"], plate["angle"], plate["area_ratio"], plate["aspect_ratio"],
        _array_digest(plate["box"]), _array_digest(plate["contour"]),
        result["threshold_method"], result["threshold_parameters"],
        result["character_count"], result["segmentation_score"],
        _array_digest(result["plate_image"]), _array_digest(result["binary_image"]),
        search.generate_character_signature(result["characters"]),
    )
    return hashlib.sha256(repr(metadata).encode()).hexdigest()


def _same_candidate(a, b):
    if a is None or b is None:
        return a is b
    return candidate_identity(a) == candidate_identity(b) and same_result(a, b)


def _verify_threshold_modes():
    # A blank plate exercises all configurations, including empty results.
    plate = np.zeros((50, 150), dtype=np.uint8)
    signatures = []
    for mode in ("full", "reduced", "remaining"):
        _, results = search.automatic_threshold_selection(plate, mode)
        signatures.append(Counter((r["method"], r["parameters"]) for r in results))
    full, reduced, remaining = signatures
    if ([len(c) for c in signatures] != [27, 9, 18]
            or reduced & remaining or reduced + remaining != full
            or sum(full.values()) != 27):
        raise AssertionError("Threshold modes must partition all 27 configurations")


def verify_stages(image):
    """Check complete occurrence multisets independently of benchmark timing."""
    expected = Counter()
    fast = Counter()
    best = None
    for result in iter_recognition_candidates(image, 0.0002, "full"):
        key = candidate_identity(result)
        expected[key] += 1
        if (result["plate_candidate"]["area_ratio"] >= 0.0004
                and allowed_result(result, CONFIGS["Test B"])):
            fast[key] += 1
        if best is None or result["segmentation_score"] > best["segmentation_score"]:
            best = result

    combined = Counter()
    overlaps = 0
    first = selected = None
    stages = {}
    for name, candidates in search.iter_recognition_stages(image):
        group = Counter()
        for result in candidates:
            small = result["plate_candidate"]["area_ratio"] < 0.0004
            if (name == "extended") != small:
                raise AssertionError(f"Incorrect area partition in {name}")
            group[candidate_identity(result)] += 1
            if first is None or result["segmentation_score"] > first["segmentation_score"]:
                first = result
            if selected is None or search.segmentation_rank(result) > search.segmentation_rank(selected):
                selected = result
        if name == "fast" and group != fast:
            raise AssertionError("Fast stage differs from the Reduced subset")
        overlaps += sum((combined & group).values())
        combined.update(group)
        stages[name] = sum(group.values())

    missing = sum((expected - combined).values())
    extra = sum((combined - expected).values())
    print(stages, "missing", missing, "extra", extra, "overlap", overlaps,
          "same multiset", expected == combined, "first tie same", _same_candidate(first, best),
          "ranked best same", _same_candidate(selected, best), flush=True)
    if (list(stages) != ["fast", "supplementary", "extended"] or overlaps
            or expected != combined or not _same_candidate(selected, best)):
        raise AssertionError("Staged search differs from Full Search")


def _measure(image, mode, baseline=search):
    """Count actual operations, including thresholds with zero valid characters."""
    module = search if mode == "staged" else baseline
    counts = Counter()
    original_filter = module.filter_plate_candidates
    crop_name = "_crop_staged_plate" if mode == "staged" else "crop_plate_candidate"
    original_crop = getattr(module, crop_name)
    original_threshold = module.automatic_threshold_selection

    def count_locations(*args, **kwargs):
        plates = original_filter(*args, **kwargs)
        counts["localizations"] += 1
        counts["plates"] += len(plates)
        return plates

    def count_crop(*args, **kwargs):
        counts["crops"] += 1
        return original_crop(*args, **kwargs)

    def count_thresholds(*args, **kwargs):
        best, ranked = original_threshold(*args, **kwargs)
        counts["threshold_searches"] += 1
        counts["evaluations"] += len(ranked)
        return best, ranked

    best = None
    best_rank = None
    with patch.object(module, "filter_plate_candidates", count_locations), \
            patch.object(module, crop_name, count_crop), \
            patch.object(module, "automatic_threshold_selection", count_thresholds):
        start = perf_counter()
        if mode == "staged":
            stages = search.iter_recognition_stages(image)
        else:
            area, thresholds = (0.0002, "full") if mode == "full" else (0.0004, "reduced")
            stages = [(mode, module.iter_recognition_candidates(image, area, thresholds))]
        for name, candidates in stages:
            step = perf_counter()
            for candidate in candidates:
                counts["valid"] += 1
                rank = search.segmentation_rank(candidate)
                if best is None or rank > best_rank:
                    best, best_rank = candidate, rank
            counts[name + "_s"] = round(perf_counter() - step, 4)
        seconds = perf_counter() - start

    if counts["localizations"] != 60:
        raise AssertionError("Expected one pass over 4 x 3 x 5 localization settings")
    print(mode, round(seconds, 4), dict(counts), flush=True)
    return seconds, counts, best


def run_stage_tests(verify, baseline=search):
    if verify:
        _verify_threshold_modes()
    modes = ["full", "reduced", "staged"]
    totals = Counter()
    print("OpenCV", cv2.__version__, "threads", cv2.getNumThreads(), "NumPy", np.__version__)
    for i, filename in enumerate(DATASET):
        image = cv2.imread(str(ROOT / "dataset" / filename))
        if image is None:
            raise FileNotFoundError(filename)
        print(filename, image.shape, flush=True)
        if verify:
            verify_stages(image)
            continue

        # Rotate mode order. Do not include image decoding, hashing or GUI work.
        metrics, best = {}, {}
        offset = i % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            elapsed, metrics[mode], best[mode] = _measure(image, mode, baseline)
            totals[mode] += elapsed
        print("Same best as Full:", {m: _same_candidate(best["full"], best[m]) for m in modes})
        for key in ("localizations", "plates", "crops", "evaluations", "valid"):
            if metrics["full"][key] != metrics["staged"][key]:
                raise AssertionError(f"Full and staged differ in {key}")
        if not _same_candidate(best["full"], best["staged"]):
            raise AssertionError("Best staged candidate differs from Full Search")

    if not verify:
        print("Average seconds:", {m: round(totals[m] / len(DATASET), 4) for m in modes})


# Step 11.11. These manually checked localization fixtures belong only to
# regression tests. Production search must never consult a filename or target.
PLATE_CASES = [
    ("Default", 70, (35, 9), (1083, 1062), "Adaptive", "Block=21, C=-5", "enhanced", "relaxed"),
    ("Default", 50, (35, 9), (1672, 1875), "Adaptive", "Block=21, C=-5", "enhanced", "split"),
    ("Default", 70, (9, 3), (494, 845), "Global", "T=180", "original", "standard"),
    ("Without HSV Equalization", 30, (35, 9), (1988, 1412), "Global", "T=200", "enhanced", "grouping"),
    ("Stronger Smoothing", 30, (9, 3), (2231, 1615), "Global", "T=230", "original", "standard"),
]


def _check_foreground(result):
    """Reproject each extracted mask into the unchanged plate coordinates."""
    binary = result["binary_image"]
    _, labels = cv2.connectedComponents(binary)
    covered = np.zeros_like(binary, dtype=bool)
    assert len(result["regions"]) == len(result["characters"])
    for region, char in zip(result["regions"], result["characters"]):
        x, y = region["x"], region["y"]
        h, w = char.shape
        assert (h, w) == (region["height"], region["width"])
        mask = char != 0
        patch = covered[y:y+h, x:x+w]
        assert not np.any(patch & mask)
        assert np.count_nonzero(mask) == region["area"]
        patch |= mask
        if "component_labels" in region:
            pair = np.isin(labels, region["component_labels"])
            assert np.array_equal(mask, pair[y:y+h, x:x+w])
            assert np.count_nonzero(pair) == region["area"]
    assert not np.any(covered & (binary == 0))
    for region in result["regions"]:
        if "split_from" in region:
            assert covered[labels == region["split_from"]].all()


def _verify_alternative_filters():
    from modules.image_segmentation import detect_character_regions

    mask = np.zeros((100, 200), np.uint8)
    for x, y, height in [(0, 10, 50), (30, 0, 65), (60, 5, 95),
                         (90, 2, 96), (120, 20, 50), (180, 10, 50)]:
        # Keep the fill ratio above 0.12 even for the tallest hollow box.
        cv2.rectangle(mask, (x, y), (x+19, y+height-1), 255, -1)
        cv2.rectangle(mask, (x+2, y+2), (x+17, y+height-3), 0, -1)
    assert [r["x"] for r in detect_character_regions(mask)] == [120]
    relaxed = detect_character_regions(mask, segmentation_mode="relaxed")
    assert [r["x"] for r in relaxed] == [30, 60, 120]

    # A single bridge joins two thick cores. An ordinary character stays intact.
    mask.fill(0)
    cv2.rectangle(mask, (12, 20), (51, 79), 255, -1)
    cv2.rectangle(mask, (56, 20), (95, 79), 255, -1)
    cv2.line(mask, (51, 48), (56, 48), 255)
    cv2.rectangle(mask, (120, 20), (149, 79), 255, 3)
    saved = mask.copy()
    for ratio in search.SPLIT_RADIUS_RATIOS:
        regions, labels = detect_character_regions(
            mask, True, segmentation_mode="split", split_radius_ratio=ratio
        )
        assert len(regions) == 3 and sum("split_from" in r for r in regions) == 2
        assert np.array_equal(labels > 0, saved > 0) and np.array_equal(mask, saved)


def _case_stream(image, enhancement, locations, sources, modes):
    plates = search._iter_cropped_plates(
        enhancement["enhanced_image"], locations, staged=True,
        original_image=image, crop_sources=sources
    )
    return search._iter_profile_candidates(
        search._profile_parameters(enhancement), plates, "full",
        search._variants(modes, search.SPLIT_RADIUS_RATIOS)
    )


def _variant_id(result):
    return (result["crop_source"], result["segmentation_mode"],
            result["split_radius_ratio"], candidate_identity(result))


def verify_alternatives():
    """Time the same real crop in cumulative configurations. No files written."""
    _verify_threshold_modes()
    _verify_alternative_filters()
    print("Median of 3 runs, milliseconds including cropping and all 27 thresholds.")
    print("Enhanced | +Original | +Relaxed | +Grouping | +Split (all radii)")
    for filename, case in zip(DATASET, PLATE_CASES, strict=True):
        profile, low, kernel, center, method, params, source, mode = case
        image = cv2.imread(str(ROOT / "dataset" / filename))
        enhancement = next(e for e in search.iter_enhancement_candidates(image)
                           if e["profile"] == profile)
        locations = search._iter_plate_locations(enhancement["enhanced_image"], 0.0002, 0.05, False)
        location = next(l for l in locations if l["canny_parameters"][0] == low
                        and l["kernel_size"] == kernel
                        and np.linalg.norm(np.array(l["plate_candidate"]["rect"][0]) - center) < 1)
        timings = []
        previous = Counter()
        for level in range(5):
            sources = search.CROP_SOURCES[:1] if level == 0 else search.CROP_SOURCES
            modes = search.SEGMENTATION_MODES[:max(1, level)]
            times = []
            for _ in range(3):
                start = perf_counter()
                results = list(_case_stream(image, enhancement, [location], sources, modes))
                times.append(1000 * (perf_counter() - start))
            timings.append(round(float(np.median(times)), 2))
            current = Counter(map(_variant_id, results))
            assert previous <= current, f"{filename} lost a previous candidate"
            previous = current

        target = next(r for r in results if r["crop_source"] == source
                      and r["segmentation_mode"] == mode and r["threshold_method"] == method
                      and r["threshold_parameters"] == params and r["split_radius_ratio"] in (None, 0.04))
        for result in results:
            _check_foreground(result)
        if mode == "grouping":
            assert any("component_labels" in r for r in target["regions"])
        if mode == "split":
            assert any("split_from" in r for r in target["regions"])
        if source == "original":
            original = search.crop_plate_candidate(image, location["plate_candidate"])
            assert np.array_equal(target["plate_image"], original)
        print(filename, timings, source, mode, target["character_count"],
              "regions", target["segmentation_score"], "score", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--verify-stages", action="store_true", help="Check candidate multisets")
    options.add_argument("--benchmark-stages", action="store_true", help="Time three independent searches")
    options.add_argument("--verify-alternatives", action="store_true",
                         help="Check optional modes on five manually verified plate crops")
    args = parser.parse_args()
    if args.verify_alternatives:
        verify_alternatives()
    elif args.verify_stages or args.benchmark_stages:
        run_stage_tests(args.verify_stages)
    else:
        main()
