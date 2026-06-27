#!/usr/bin/env python3
"""Build qualitative inference figures without sending images to any API/model."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont


MOUTH_OUTER = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
]
MOUTH_INNER = [
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
]
MOUTH_ALL = sorted(set(MOUTH_OUTER + MOUTH_INNER))
MOUTH_CONNECTION_GROUPS = (
    ("outer_bottom_left", "outer", ((61, 146), (146, 91), (91, 181), (181, 84), (84, 17))),
    ("outer_bottom_right", "outer", ((17, 314), (314, 405), (405, 321), (321, 375), (375, 291))),
    ("inner_bottom_left", "inner", ((78, 95), (95, 88), (88, 178), (178, 87), (87, 14))),
    ("inner_bottom_right", "inner", ((14, 317), (317, 402), (402, 318), (318, 324), (324, 308))),
    ("outer_top_left", "outer", ((61, 185), (185, 40), (40, 39), (39, 37), (37, 0))),
    ("outer_top_right", "outer", ((0, 267), (267, 269), (269, 270), (270, 409), (409, 291))),
    ("inner_top_left", "inner", ((78, 191), (191, 80), (80, 81), (81, 82), (82, 13))),
    ("inner_top_right", "inner", ((13, 312), (312, 311), (311, 310), (310, 415), (415, 308))),
)
STABLE_FACE = [33, 133, 159, 145, 362, 263, 386, 374, 1, 4, 168]
LEFT_EYE = [33, 133, 159, 145]
RIGHT_EYE = [362, 263, 386, 374]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/inference_comparison.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/main_result_paper_style"))
    parser.add_argument("--frames-per-domain", type=int, default=None)
    parser.add_argument("--candidate-limit", type=int, default=None)
    parser.add_argument("--sample-mead", default=None, help="Optional MEAD filename/stem override")
    parser.add_argument("--sample-hdtf", default=None, help="Optional HDTF filename/stem override")
    parser.add_argument("--inference-dim-factor", type=float, default=None)
    parser.add_argument("--inference-saturation", type=float, default=None)
    parser.add_argument("--mouth-line-width", type=float, default=None)
    parser.add_argument("--mouth-line-alpha", type=float, default=None)
    parser.add_argument("--mouth-contour-color", default=None, help="RGB hex color, e.g. #49E1D2")
    parser.add_argument("--mouth-supersample", type=int, default=None)
    parser.add_argument("--scan-only", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty config: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalized_video_name(name: str) -> str:
    return unicodedata.normalize("NFKC", name).lstrip("\ufeff").strip()


def video_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Video root does not exist: {root}")
    return sorted(
        (path for path in root.iterdir() if path.is_file() and path.suffix.lower() == ".mp4"),
        key=lambda path: path.name,
    )


def indexed_videos(root: Path) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    exact: dict[str, Path] = {}
    normalized: dict[str, list[Path]] = defaultdict(list)
    for path in video_files(root):
        exact[path.name] = path
        normalized[normalized_video_name(path.name)].append(path)
    return exact, normalized


def choose_match(
    canonical_name: str,
    exact: dict[str, Path],
    normalized: dict[str, list[Path]],
) -> tuple[Path | None, str]:
    if canonical_name in exact:
        duplicates = normalized.get(normalized_video_name(canonical_name), [])
        status = "exact" if len(duplicates) == 1 else "exact_with_normalized_duplicate"
        return exact[canonical_name], status
    candidates = normalized.get(normalized_video_name(canonical_name), [])
    if len(candidates) == 1:
        return candidates[0], "normalized"
    if len(candidates) > 1:
        return None, "ambiguous_normalized_match"
    return None, "missing"


def scan_manifest(config: dict[str, Any], output_dir: Path) -> dict[str, list[dict[str, Any]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, list[dict[str, Any]]] = {}
    report: dict[str, Any] = {"domains": {}}

    for domain, domain_cfg in config["domains"].items():
        gt_root = Path(domain_cfg["ground_truth"])
        gt_files = video_files(gt_root)
        gt_names = {path.name for path in gt_files}
        rows: list[dict[str, Any]] = []
        indexes: dict[str, tuple[dict[str, Path], dict[str, list[Path]]]] = {}
        model_report: dict[str, Any] = {}

        for model in config["models"]:
            model_root = Path(model["roots"][domain])
            exact, normalized = indexed_videos(model_root)
            indexes[model["name"]] = (exact, normalized)
            extras = sorted(name for name in exact if normalized_video_name(name) not in {
                normalized_video_name(gt_name) for gt_name in gt_names
            })
            duplicates = {
                key: [str(path) for path in paths]
                for key, paths in normalized.items()
                if len(paths) > 1
            }
            model_report[model["name"]] = {
                "root": str(model_root),
                "video_count": len(exact),
                "extras": extras,
                "normalized_duplicates": duplicates,
            }

        for gt_path in gt_files:
            row: dict[str, Any] = {
                "domain": domain,
                "video_name": gt_path.name,
                "stem": gt_path.stem,
                "Ground truth": str(gt_path),
                "all_models_available": True,
            }
            for model in config["models"]:
                exact, normalized = indexes[model["name"]]
                path, status = choose_match(gt_path.name, exact, normalized)
                row[model["name"]] = str(path) if path else ""
                row[f"{model['name']}__status"] = status
                if path is None:
                    row["all_models_available"] = False
            rows.append(row)

        manifest[domain] = rows
        report["domains"][domain] = {
            "ground_truth_count": len(gt_files),
            "complete_rows": sum(bool(row["all_models_available"]) for row in rows),
            "models": model_report,
        }

    fieldnames = ["domain", "video_name", "stem", "Ground truth", "all_models_available"]
    for model in config["models"]:
        fieldnames.extend([model["name"], f"{model['name']}__status"])
    with (output_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rows in manifest.values():
            writer.writerows(rows)
    write_json(output_dir / "scan_report.json", report)
    return manifest


def write_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def video_metadata(path: str | Path) -> dict[str, float | int]:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty video: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video metadata: {path}")
    return {
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration": frames / fps,
    }


def read_frame_at(path: str | Path, timestamp: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return frame if ok and frame is not None and frame.size > 0 else None


def evenly_spaced(values: Sequence[Any], limit: int) -> list[Any]:
    if limit <= 0 or len(values) <= limit:
        return list(values)
    indexes = np.linspace(0, len(values) - 1, limit).round().astype(int)
    return [values[index] for index in indexes]


def timestamp_grid(duration: float, count: int, edge: float = 0.30) -> list[float]:
    if duration <= 0:
        return []
    start = min(edge, duration * 0.10)
    end = max(start, duration - edge)
    if count <= 1 or math.isclose(start, end):
        return [(start + end) / 2.0]
    return np.linspace(start, end, count).tolist()


def detect_landmarks(mesh: Any, frame: np.ndarray) -> np.ndarray | None:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = mesh.process(rgb)
    if not result.multi_face_landmarks:
        return None
    height, width = frame.shape[:2]
    return np.asarray(
        [(landmark.x * width, landmark.y * height) for landmark in result.multi_face_landmarks[0].landmark],
        dtype=np.float32,
    )


def eye_distance(points: np.ndarray) -> float:
    left = points[LEFT_EYE].mean(axis=0)
    right = points[RIGHT_EYE].mean(axis=0)
    return max(float(np.linalg.norm(left - right)), 1.0)


def mouth_aperture(points: np.ndarray) -> float:
    upper = points[[13, 82, 312]].mean(axis=0)
    lower = points[[14, 87, 317]].mean(axis=0)
    return float(np.linalg.norm(upper - lower) / eye_distance(points))


def mouth_nme(gt_points: np.ndarray, pred_points: np.ndarray) -> float | None:
    matrix, _ = cv2.estimateAffinePartial2D(
        pred_points[STABLE_FACE],
        gt_points[STABLE_FACE],
        method=cv2.LMEDS,
    )
    if matrix is None:
        return None
    pred_h = np.hstack([pred_points[MOUTH_ALL], np.ones((len(MOUTH_ALL), 1), dtype=np.float32)])
    aligned = pred_h @ matrix.T
    error = np.linalg.norm(aligned - gt_points[MOUTH_ALL], axis=1).mean()
    return float(error / eye_distance(gt_points))


def laplacian_sharpness(frame: np.ndarray, points: np.ndarray) -> float:
    mouth = points[MOUTH_ALL]
    x1, y1 = np.floor(mouth.min(axis=0)).astype(int)
    x2, y2 = np.ceil(mouth.max(axis=0)).astype(int)
    pad_x = max(4, (x2 - x1) // 3)
    pad_y = max(4, (y2 - y1) // 2)
    height, width = frame.shape[:2]
    crop = frame[max(0, y1 - pad_y):min(height, y2 + pad_y), max(0, x1 - pad_x):min(width, x2 + pad_x)]
    if crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def evaluate_pair(
    mesh: Any,
    gt_path: str,
    ours_path: str,
    timestamp: float,
) -> dict[str, float] | None:
    gt_frame = read_frame_at(gt_path, timestamp)
    ours_frame = read_frame_at(ours_path, timestamp)
    if gt_frame is None or ours_frame is None:
        return None
    gt_points = detect_landmarks(mesh, gt_frame)
    ours_points = detect_landmarks(mesh, ours_frame)
    if gt_points is None or ours_points is None:
        return None
    nme = mouth_nme(gt_points, ours_points)
    if nme is None:
        return None
    return {
        "timestamp": timestamp,
        "nme": nme,
        "aperture": mouth_aperture(gt_points),
        "sharpness": laplacian_sharpness(gt_frame, gt_points),
    }


def score_candidates(
    domain: str,
    rows: list[dict[str, Any]],
    mesh: Any,
    ours_model: str,
    candidate_limit: int,
    timestamp_count: int,
) -> list[dict[str, Any]]:
    complete = [row for row in rows if row["all_models_available"]]
    candidates = evenly_spaced(complete, candidate_limit)
    scores: list[dict[str, Any]] = []
    for index, row in enumerate(candidates, start=1):
        try:
            gt_meta = video_metadata(row["Ground truth"])
            ours_meta = video_metadata(row[ours_model])
            duration = min(float(gt_meta["duration"]), float(ours_meta["duration"]))
            metrics = [
                metric
                for timestamp in timestamp_grid(duration, timestamp_count)
                if (metric := evaluate_pair(mesh, row["Ground truth"], row[ours_model], timestamp)) is not None
            ]
            detection_rate = len(metrics) / max(timestamp_count, 1)
            if metrics:
                nmes = [metric["nme"] for metric in metrics]
                apertures = [metric["aperture"] for metric in metrics]
                sharpness = [metric["sharpness"] for metric in metrics]
                aperture_range = max(apertures) - min(apertures)
                median_aperture = statistics.median(apertures)
                articulation_score = median_aperture + 0.5 * aperture_range
                median_sharpness = statistics.median(sharpness)
                score = (
                    statistics.median(nmes)
                    - 0.06 * min(articulation_score, 0.50)
                    + max(0.0, 0.045 - aperture_range) * 0.7
                    + max(0.0, 25.0 - median_sharpness) * 0.0005
                    + (1.0 - detection_rate) * 0.3
                )
                scores.append({
                    "domain": domain,
                    "video_name": row["video_name"],
                    "selection_score": score,
                    "median_mouth_nme": statistics.median(nmes),
                    "median_aperture": median_aperture,
                    "aperture_range": aperture_range,
                    "articulation_score": articulation_score,
                    "median_sharpness": median_sharpness,
                    "detection_rate": detection_rate,
                    "candidate_index": index,
                })
        except (FileNotFoundError, RuntimeError) as error:
            scores.append({
                "domain": domain,
                "video_name": row["video_name"],
                "selection_score": float("inf"),
                "error": str(error),
                "candidate_index": index,
            })
    return sorted(scores, key=lambda item: item["selection_score"])


def resolve_override(rows: list[dict[str, Any]], value: str | None) -> dict[str, Any] | None:
    if not value:
        return None
    target = value if value.lower().endswith(".mp4") else f"{value}.mp4"
    for row in rows:
        if row["video_name"] == target:
            if not row["all_models_available"]:
                raise ValueError(f"Requested sample is incomplete: {target}")
            return row
    raise ValueError(f"Requested sample not found: {target}")


def select_frames(
    mesh: Any,
    row: dict[str, Any],
    model_names: Sequence[str],
    ours_model: str,
    dense_count: int,
    frame_count: int,
) -> tuple[list[float], list[dict[str, float]]]:
    durations = [float(video_metadata(row["Ground truth"])["duration"])]
    durations.extend(float(video_metadata(row[name])["duration"]) for name in model_names)
    common_duration = min(durations)
    metrics = [
        metric
        for timestamp in timestamp_grid(common_duration, dense_count)
        if (metric := evaluate_pair(mesh, row["Ground truth"], row[ours_model], timestamp)) is not None
    ]
    if len(metrics) < frame_count:
        raise RuntimeError(f"Not enough valid landmark frames for {row['video_name']}")

    nme_limit = float(np.quantile([metric["nme"] for metric in metrics], 0.70))
    valid = [metric for metric in metrics if metric["nme"] <= nme_limit]
    valid = valid if len(valid) >= frame_count else metrics
    sharpness_limit = float(np.quantile([metric["sharpness"] for metric in valid], 0.30))
    clear = [metric for metric in valid if metric["sharpness"] >= sharpness_limit]
    clear = clear if len(clear) >= frame_count else valid
    aperture_scale = max(max(metric["aperture"] for metric in clear), 1e-6)
    sharpness_scale = max(max(metric["sharpness"] for metric in clear), 1e-6)
    nme_scale = max(max(metric["nme"] for metric in clear), 1e-6)
    ranked = sorted(
        clear,
        key=lambda metric: (
            metric["aperture"] / aperture_scale
            + 0.20 * metric["sharpness"] / sharpness_scale
            - 0.25 * metric["nme"] / nme_scale
        ),
        reverse=True,
    )
    selected: list[dict[str, float]] = []
    min_spacing = max(0.24, common_duration / (dense_count * 1.2))
    for metric in ranked:
        if all(abs(metric["timestamp"] - old["timestamp"]) >= min_spacing for old in selected):
            selected.append(metric)
        if len(selected) == frame_count:
            break
    if len(selected) < frame_count:
        for metric in ranked:
            if metric not in selected:
                selected.append(metric)
            if len(selected) == frame_count:
                break
    selected = sorted(selected[:frame_count], key=lambda item: item["timestamp"])
    return [metric["timestamp"] for metric in selected], metrics


def map_gt_landmarks_to_target(
    gt_points: np.ndarray | None,
    target_points: np.ndarray | None,
) -> np.ndarray | None:
    if gt_points is None or target_points is None:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(
        gt_points[STABLE_FACE],
        target_points[STABLE_FACE],
        method=cv2.LMEDS,
    )
    if matrix is None:
        return None
    homogeneous = np.hstack([
        gt_points,
        np.ones((len(gt_points), 1), dtype=np.float32),
    ])
    return homogeneous @ matrix.T


def centripetal_closed_curve(
    points: np.ndarray,
    samples_per_segment: int = 24,
) -> np.ndarray:
    if len(points) < 3:
        return points.astype(np.float32)

    curve: list[np.ndarray] = []
    count = len(points)
    for index in range(count):
        p0 = points[(index - 1) % count].astype(np.float64)
        p1 = points[index].astype(np.float64)
        p2 = points[(index + 1) % count].astype(np.float64)
        p3 = points[(index + 2) % count].astype(np.float64)

        def next_t(value: float, first: np.ndarray, second: np.ndarray) -> float:
            return value + max(float(np.linalg.norm(second - first) ** 0.5), 1e-4)

        t0 = 0.0
        t1 = next_t(t0, p0, p1)
        t2 = next_t(t1, p1, p2)
        t3 = next_t(t2, p2, p3)
        for t in np.linspace(t1, t2, samples_per_segment, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            curve.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    curve.append(points[0])
    return np.asarray(curve, dtype=np.float32)


def rgb_hex_to_bgr(value: str, fallback: tuple[int, int, int]) -> np.ndarray:
    text = value.strip().lstrip("#") if value else ""
    if len(text) != 6:
        return np.asarray(fallback, dtype=np.float32)
    try:
        red = int(text[0:2], 16)
        green = int(text[2:4], 16)
        blue = int(text[4:6], 16)
    except ValueError:
        return np.asarray(fallback, dtype=np.float32)
    return np.asarray((blue, green, red), dtype=np.float32)


def edge_chain_points(points: np.ndarray, edges: Sequence[tuple[int, int]]) -> np.ndarray:
    indexes = [edges[0][0], *(end for _, end in edges)]
    return points[indexes].astype(np.float32)


def style_frame_background(
    frame: np.ndarray,
    content_mask: np.ndarray | None,
    dim_factor: float,
    saturation: float,
) -> np.ndarray:
    base = frame.astype(np.float32)
    dim_factor = float(np.clip(dim_factor, 0.0, 1.0))
    saturation = float(np.clip(saturation, 0.0, 1.0))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None]
    styled = (gray * (1.0 - saturation) + base * saturation) * dim_factor
    if content_mask is None:
        return styled
    mask = content_mask.astype(np.float32)[..., None]
    return base * (1.0 - mask) + styled * mask


def draw_mouth_overlay(
    frame: np.ndarray,
    points: np.ndarray | None,
    content_mask: np.ndarray | None = None,
    dim_factor: float = 1.0,
    saturation: float = 1.0,
    mouth_line_width: float = 0.72,
    mouth_line_alpha: float = 0.96,
    mouth_contour_color: str = "#49E1D2",
    supersample: int = 8,
) -> np.ndarray:
    output = style_frame_background(frame, content_mask, dim_factor, saturation)
    if points is None:
        return np.clip(np.round(output), 0, 255).astype(np.uint8)

    height, width = frame.shape[:2]
    high_size = (width * supersample, height * supersample)
    line_thickness = max(1, int(round(mouth_line_width * supersample)))
    line_alpha = float(np.clip(mouth_line_alpha, 0.0, 1.0))
    color = rgb_hex_to_bgr(mouth_contour_color, (210, 225, 73))

    for _, _, edges in MOUTH_CONNECTION_GROUPS:
        chain = edge_chain_points(points, edges)
        path = np.round(chain * supersample).astype(np.int32).reshape((-1, 1, 2))
        high_alpha = np.zeros((high_size[1], high_size[0]), dtype=np.uint8)
        cv2.polylines(high_alpha, [path], False, 255, line_thickness, cv2.LINE_AA)
        alpha = cv2.resize(
            high_alpha.astype(np.float32) / 255.0,
            (width, height),
            interpolation=cv2.INTER_AREA,
        )
        alpha = (alpha * line_alpha)[..., None]
        output = output * (1.0 - alpha) + color * alpha
    return np.clip(np.round(output), 0, 255).astype(np.uint8)


def letterbox_with_points(
    frame: np.ndarray,
    points: np.ndarray | None,
    size: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 245, dtype=np.uint8)
    content_mask = np.zeros((size, size), dtype=np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    content_mask[y:y + resized.shape[0], x:x + resized.shape[1]] = 1
    if points is None:
        return canvas, None, content_mask
    mapped = points.copy()
    mapped[:, 0] = mapped[:, 0] * scale + x
    mapped[:, 1] = mapped[:, 1] * scale + y
    return canvas, mapped, content_mask


def font_path() -> str:
    candidates = [
        "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    return next((path for path in candidates if Path(path).is_file()), candidates[-1])


def draw_centered_text(
    image: np.ndarray,
    text: str,
    font: ImageFont.FreeTypeFont,
    color: tuple[int, int, int] = (25, 25, 25),
    x_range: tuple[int, int] | None = None,
) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    box = draw.textbbox((0, 0), text, font=font)
    text_width = box[2] - box[0]
    text_height = box[3] - box[1]
    start, end = x_range if x_range else (0, image.shape[1])
    x = start + (end - start - text_width) // 2
    y = (image.shape[0] - text_height) // 2 - box[1]
    draw.text((x, y), text, font=font, fill=color)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def render_comparison(
    mesh: Any,
    config: dict[str, Any],
    domains: Sequence[str],
    rows: dict[str, dict[str, Any]],
    selections: dict[str, Any],
) -> np.ndarray:
    cell = int(config.get("cell_size", 220))
    label_width = int(config.get("label_width", 210))
    title_height = int(config.get("title_height", 70))
    divider_width = int(config.get("divider_width", 6))
    frame_width = sum(cell * len(selections[domain]["timestamps"]) for domain in domains)
    width = label_width + frame_width + divider_width * max(0, len(domains) - 1)
    title_font = ImageFont.truetype(font_path(), int(config.get("title_font_size", 28)))
    label_font = ImageFont.truetype(font_path(), int(config.get("label_font_size", 23)))
    small_font = ImageFont.truetype(font_path(), int(config.get("small_font_size", 18)))
    model_by_name = {model["name"]: model for model in config["models"]}
    ours_model = str(config.get("ours_model", "Ours"))
    if ours_model not in model_by_name:
        raise ValueError(f"Unknown ours_model: {ours_model}")
    configured_order = config.get("visualization_order", list(model_by_name))
    if len(configured_order) != len(model_by_name) or set(configured_order) != set(model_by_name):
        raise ValueError("visualization_order must contain every configured model exactly once")
    cropped_models = set(config.get("cropped_face_models", []))
    unknown_cropped = cropped_models - set(model_by_name)
    if unknown_cropped:
        raise ValueError(f"Unknown cropped-face models: {sorted(unknown_cropped)}")
    order = ["Ground truth", *configured_order]

    header = np.full((title_height, width, 3), 255, dtype=np.uint8)
    domain_x: dict[str, int] = {}
    x_cursor = label_width
    for index, domain in enumerate(domains):
        if index:
            x_cursor += divider_width
        domain_x[domain] = x_cursor
        block_width = cell * len(selections[domain]["timestamps"])
        header_block = draw_centered_text(
            header[:, x_cursor:x_cursor + block_width].copy(),
            domain,
            title_font,
        )
        header[:, x_cursor:x_cursor + block_width] = header_block
        x_cursor += block_width

    gt_cache: dict[tuple[str, int], tuple[np.ndarray | None, np.ndarray | None]] = {}
    for domain in domains:
        gt_path = rows[domain]["Ground truth"]
        for frame_index, timestamp in enumerate(selections[domain]["timestamps"]):
            gt_frame = read_frame_at(gt_path, timestamp)
            gt_points = detect_landmarks(mesh, gt_frame) if gt_frame is not None else None
            gt_cache[(domain, frame_index)] = (gt_frame, gt_points)

    blocks: list[np.ndarray] = [header]
    for name in order:
        label = "Ground truth" if name == "Ground truth" else model_by_name[name]["display_name"]
        row_image = np.full((cell, width, 3), 255, dtype=np.uint8)
        label_color = (190, 30, 30) if name == ours_model else (25, 25, 25)
        label_cell = draw_centered_text(row_image[:, :label_width].copy(), label, label_font, label_color)
        row_image[:, :label_width] = label_cell
        for domain in domains:
            path = rows[domain][name]
            for frame_index, timestamp in enumerate(selections[domain]["timestamps"]):
                x1 = domain_x[domain] + frame_index * cell
                gt_frame, gt_points = gt_cache[(domain, frame_index)]
                if name == "Ground truth":
                    frame = gt_frame
                    reference_points = gt_points
                else:
                    frame = read_frame_at(path, timestamp)
                    target_points = detect_landmarks(mesh, frame) if frame is not None else None
                    reference_points = map_gt_landmarks_to_target(gt_points, target_points)
                if frame is None:
                    missing = np.full((cell, cell, 3), 230, dtype=np.uint8)
                    missing = draw_centered_text(missing, "MISSING", small_font, (180, 30, 30))
                    row_image[:, x1:x1 + cell] = missing
                    continue
                cell_frame, cell_points, content_mask = letterbox_with_points(frame, reference_points, cell)
                row_image[:, x1:x1 + cell] = draw_mouth_overlay(
                    cell_frame,
                    cell_points,
                    content_mask,
                    dim_factor=(
                        1.0 if name == "Ground truth"
                        else float(config.get("inference_dim_factor", 0.68))
                    ),
                    saturation=(
                        1.0 if name == "Ground truth"
                        else float(config.get("inference_saturation", 0.82))
                    ),
                    mouth_line_width=float(config.get("mouth_line_width", 0.72)),
                    mouth_line_alpha=float(config.get("mouth_line_alpha", 0.96)),
                    mouth_contour_color=str(config.get("mouth_contour_color", "#49E1D2")),
                    supersample=int(config.get("mouth_supersample", 8)),
                )
        if name == ours_model:
            cv2.rectangle(
                row_image,
                (label_width, 1),
                (width - 2, cell - 2),
                (130, 255, 0),
                3,
                cv2.LINE_AA,
            )
        if name in cropped_models:
            cv2.rectangle(
                row_image,
                (label_width, 1),
                (width - 2, cell - 2),
                (0, 0, 210),
                3,
                cv2.LINE_AA,
            )
        blocks.append(row_image)
    return cv2.vconcat(blocks)


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_image(path: Path, image: np.ndarray, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path, format="PNG", dpi=(dpi, dpi), compress_level=3)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Saved image is missing or empty: {path}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model_names = [model["name"] for model in config["models"]]
    ours_model = str(config.get("ours_model", "Ours"))
    if ours_model not in model_names:
        raise ValueError(f"Unknown ours_model: {ours_model}")
    if args.frames_per_domain is not None:
        config["frames_per_domain"] = args.frames_per_domain
    if args.candidate_limit is not None:
        config["candidate_limit"] = args.candidate_limit
    if args.inference_dim_factor is not None:
        config["inference_dim_factor"] = args.inference_dim_factor
    if args.inference_saturation is not None:
        config["inference_saturation"] = args.inference_saturation
    if args.mouth_line_width is not None:
        config["mouth_line_width"] = args.mouth_line_width
    if args.mouth_line_alpha is not None:
        config["mouth_line_alpha"] = args.mouth_line_alpha
    if args.mouth_contour_color is not None:
        config["mouth_contour_color"] = args.mouth_contour_color
    if args.mouth_supersample is not None:
        config["mouth_supersample"] = args.mouth_supersample
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Scanning and matching videos...")
    manifest = scan_manifest(config, args.output_dir)
    if args.scan_only:
        print(f"Scan completed: {args.output_dir}")
        return

    mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )
    all_scores: list[dict[str, Any]] = []
    selections: dict[str, Any] = {}
    selected_rows: dict[str, dict[str, Any]] = {}
    configured_samples = config.get("selected_samples", {})
    configured_timestamps = config.get("selected_timestamps", {})
    cli_samples = {"MEAD": args.sample_mead, "HDTF": args.sample_hdtf}
    sample_overrides = {
        domain: cli_samples.get(domain) or configured_samples.get(domain)
        for domain in config["domains"]
    }

    try:
        print("[2/3] Loading selected samples and frames...")
        for domain, rows in manifest.items():
            selected_row = resolve_override(rows, sample_overrides.get(domain))
            if selected_row is None:
                scores = score_candidates(
                    domain,
                    rows,
                    mesh,
                    ours_model,
                    int(config.get("candidate_limit", 30)),
                    int(config.get("candidate_timestamps", 9)),
                )
                all_scores.extend(scores)
                valid_scores = [score for score in scores if math.isfinite(score["selection_score"])]
                if not valid_scores:
                    raise RuntimeError(f"No valid candidate sample for {domain}")
                selected_name = valid_scores[0]["video_name"]
                selected_row = next(row for row in rows if row["video_name"] == selected_name)

            fixed_timestamps = configured_timestamps.get(domain)
            if fixed_timestamps is not None:
                timestamps = [float(timestamp) for timestamp in fixed_timestamps]
                expected_frames = int(config.get("frames_per_domain", len(timestamps)))
                if len(timestamps) != expected_frames:
                    raise ValueError(f"Expected {expected_frames} timestamps for {domain}")
                dense_metrics = []
            else:
                timestamps, dense_metrics = select_frames(
                    mesh,
                    selected_row,
                    model_names,
                    ours_model,
                    int(config.get("dense_timestamps", 25)),
                    int(config.get("frames_per_domain", 4)),
                )
            selections[domain] = {
                "video_name": selected_row["video_name"],
                "timestamps": timestamps,
                "dense_metrics": dense_metrics,
            }
            selected_rows[domain] = selected_row

        print("[3/3] Rendering comparison figures...")
        output_dpi = int(config.get("output_dpi", 300))
        for domain in config["domains"]:
            figure = render_comparison(mesh, config, [domain], selected_rows, selections)
            save_image(args.output_dir / f"comparison_{domain}.png", figure, output_dpi)
        combined = render_comparison(
            mesh,
            config,
            list(config["domains"]),
            selected_rows,
            selections,
        )
        save_image(args.output_dir / "comparison_combined.png", combined, output_dpi)
    finally:
        mesh.close()

    write_csv(args.output_dir / "sample_scores.csv", all_scores)
    write_json(args.output_dir / "selection.json", selections)

    print(f"Completed. Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
