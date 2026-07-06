from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Bubble:
    question: str
    choice: str
    x: int
    y: int
    radius: int


@dataclass(frozen=True)
class BubbleScore:
    bubble: Bubble
    fill_ratio: float
    filled: bool


DEFAULT_BUBBLE_MASK_SCALE = 0.65
DEFAULT_RELATIVE_FILL_DELTA = 0.06
DEFAULT_MIN_CHOICE_GAP = 0.04
DEFAULT_BASELINE_COUNT = 5


AIUEOKAKI_CHOICES = ["ア", "イ", "ウ", "エ", "オ", "カ", "キ"]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8-sig", "cp932"):
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return []


def read_layout(path: Path) -> list[Bubble]:
    rows = read_csv_rows(path)

    bubbles: list[Bubble] = []
    required = {"question", "choice", "x", "y", "radius"}
    if not rows:
        raise ValueError(f"Layout CSV is empty: {path}")
    if not required.issubset(rows[0].keys()):
        raise ValueError(f"Layout CSV must contain columns: {', '.join(sorted(required))}")

    for row in rows:
        bubbles.append(
            Bubble(
                question=row["question"].strip(),
                choice=row["choice"].strip(),
                x=int(float(row["x"])),
                y=int(float(row["y"])),
                radius=int(float(row["radius"])),
            )
        )
    return bubbles


def read_answer_key(path: Path) -> dict[str, str]:
    rows = read_csv_rows(path)

    required = {"question", "answer"}
    if not rows:
        raise ValueError(f"Answer key CSV is empty: {path}")
    if not required.issubset(rows[0].keys()):
        raise ValueError(f"Answer key CSV must contain columns: {', '.join(sorted(required))}")

    return {row["question"].strip(): row["answer"].strip() for row in rows}


def render_pdf_page(path: Path, pdf_page: int, pdf_dpi: int, pdf_rotation: int) -> np.ndarray:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise ImportError("PDF input requires pypdfium2. Install it with: python -m pip install pypdfium2") from exc

    pdf = pdfium.PdfDocument(str(path))
    page_index = pdf_page - 1
    if page_index < 0 or page_index >= len(pdf):
        raise ValueError(f"PDF page must be between 1 and {len(pdf)}: {pdf_page}")
    pil_image = (
        pdf[page_index]
        .render(scale=pdf_dpi / 72, rotation=pdf_rotation)
        .to_pil()
        .convert("RGB")
    )
    rgb = np.array(pil_image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def score_layout_fit(image: np.ndarray, bubbles: list[Bubble], dark_threshold: int) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    values: list[float] = []
    for bubble in bubbles:
        height, width = gray.shape[:2]
        if not (bubble.radius <= bubble.x < width - bubble.radius and bubble.radius <= bubble.y < height - bubble.radius):
            return -1.0
        values.append(score_bubble(gray, bubble, dark_threshold, min_fill_ratio=1.0, mask_radius_scale=1.0).fill_ratio)
    return float(np.mean(values)) if values else -1.0


def read_image(
    path: Path,
    pdf_page: int,
    pdf_dpi: int,
    pdf_rotation: str,
    orientation_layout: list[Bubble],
    dark_threshold: int,
) -> tuple[np.ndarray, int | None]:
    if path.suffix.lower() == ".pdf":
        if pdf_rotation == "auto":
            candidates = [
                (rotation, render_pdf_page(path, pdf_page, pdf_dpi, rotation))
                for rotation in (0, 90, 180, 270)
            ]
            rotation, image = max(
                candidates,
                key=lambda item: score_layout_fit(item[1], orientation_layout, dark_threshold),
            )
            return image, rotation
        rotation = int(pdf_rotation)
        return render_pdf_page(path, pdf_page, pdf_dpi, rotation), rotation

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image, None


def grouped_line_centers(axis_counts: np.ndarray, threshold: int, max_gap: int = 3) -> list[int]:
    indexes = np.where(axis_counts > threshold)[0]
    if len(indexes) == 0:
        return []

    groups: list[tuple[int, int]] = []
    start = prev = int(indexes[0])
    for raw in indexes[1:]:
        value = int(raw)
        if value <= prev + max_gap:
            prev = value
        else:
            groups.append((start, prev))
            start = prev = value
    groups.append((start, prev))
    return [(start + end) // 2 for start, end in groups]


def find_regular_sequence(
    candidates: list[int],
    length: int,
    min_gap: int,
    max_gap: int,
    max_error: int,
) -> list[int]:
    best: list[int] = []
    best_error: float | None = None
    values = sorted(candidates)

    for first_index, first in enumerate(values):
        for second in values[first_index + 1 :]:
            step = second - first
            if step < min_gap:
                continue
            if step > max_gap:
                break

            sequence: list[int] = []
            total_error = 0.0
            for offset in range(length):
                expected = first + step * offset
                nearest = min(values, key=lambda value: abs(value - expected))
                error = abs(nearest - expected)
                if error > max_error:
                    sequence = []
                    break
                sequence.append(nearest)
                total_error += error

            if len(sequence) == length and len(set(sequence)) == length:
                if best_error is None or total_error < best_error:
                    best = sequence
                    best_error = total_error

    return best


def detect_aiueokaki_layout(image: np.ndarray, radius: int | None = None) -> list[Bubble]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = gray < 150

    col_counts = dark.sum(axis=0)
    row_counts = dark.sum(axis=1)

    best_x: list[int] = []
    best_y: list[int] = []
    best_score: float | None = None
    for x_threshold in (220, 180, 150, 120, 100, 80, 60, 40):
        x_lines = grouped_line_centers(col_counts, threshold=x_threshold)
        x_options: list[tuple[list[int], int]] = []
        full_x = find_regular_sequence(x_lines, length=9, min_gap=120, max_gap=260, max_error=30)
        if len(full_x) == 9:
            x_options.append((full_x[1:], 80))
        answer_x = find_regular_sequence(x_lines, length=8, min_gap=120, max_gap=260, max_error=30)
        if len(answer_x) == 8:
            x_options.append((answer_x, 0))
        if not x_options:
            continue

        for y_threshold in (260, 220, 180, 150, 120, 100, 80, 60, 40):
            y_lines = grouped_line_centers(row_counts, threshold=y_threshold)
            y_options: list[tuple[list[int], int]] = []
            full_y = find_regular_sequence(y_lines, length=12, min_gap=35, max_gap=120, max_error=24)
            if len(full_y) == 12:
                y_options.append((full_y[1:], 80))
            answer_y = find_regular_sequence(y_lines, length=11, min_gap=35, max_gap=120, max_error=24)
            if len(answer_y) == 11:
                y_options.append((answer_y, 0))
            if not y_options:
                continue

            for candidate_x, x_bonus in x_options:
                for candidate_y, y_bonus in y_options:
                    x_step = (candidate_x[-1] - candidate_x[0]) / 7
                    y_step = (candidate_y[-1] - candidate_y[0]) / 10
                    aspect = x_step / y_step if y_step else 0
                    if x_step < 120 or y_step < 45 or not 1.6 <= aspect <= 3.6:
                        continue

                    score = x_threshold + y_threshold + x_bonus + y_bonus - abs(aspect - 2.7) * 20
                    if best_score is None or score > best_score:
                        best_x = candidate_x
                        best_y = candidate_y
                        best_score = score

    if len(best_x) != 8 or len(best_y) != 11:
        raise ValueError(
            "Could not detect the アイウエオカキ answer table. "
            "Try using the fixed layout CSV or a clearer scan."
        )

    x_centers = [(best_x[i] + best_x[i + 1]) // 2 for i in range(7)]
    y_centers = [(best_y[i] + best_y[i + 1]) // 2 for i in range(10)]
    if radius is None:
        x_step = (best_x[-1] - best_x[0]) / 7
        y_step = (best_y[-1] - best_y[0]) / 10
        radius = max(12, min(30, int(round(min(x_step, y_step) * 0.32))))
    return [
        Bubble(str(question_index), choice, x, y, radius)
        for question_index, y in enumerate(y_centers, start=1)
        for choice, x in zip(AIUEOKAKI_CHOICES, x_centers)
    ]


def crop_student_id(image: np.ndarray, output_dir: Path) -> str:
    height, width = image.shape[:2]
    x0 = int(width * 0.075)
    x1 = int(width * 0.235)
    y0 = int(height * 0.265)
    y1 = int(height * 0.385)
    crop = image[y0:y1, x0:x1]
    crop_path = output_dir / "student_id_crop.png"
    cv2.imwrite(str(crop_path), crop)
    return str(crop_path)


def score_bubble(
    gray: np.ndarray,
    bubble: Bubble,
    dark_threshold: int,
    min_fill_ratio: float,
    mask_radius_scale: float = DEFAULT_BUBBLE_MASK_SCALE,
) -> BubbleScore:
    height, width = gray.shape[:2]
    score_radius = max(1, int(round(bubble.radius * mask_radius_scale)))
    x0 = max(0, bubble.x - score_radius)
    y0 = max(0, bubble.y - score_radius)
    x1 = min(width, bubble.x + score_radius + 1)
    y1 = min(height, bubble.y + score_radius + 1)

    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        raise ValueError(f"Bubble is outside the image: {bubble}")

    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - bubble.x) ** 2 + (yy - bubble.y) ** 2 <= score_radius**2
    dark = roi[mask] < dark_threshold
    fill_ratio = float(np.count_nonzero(dark) / np.count_nonzero(mask))
    return BubbleScore(bubble=bubble, fill_ratio=fill_ratio, filled=fill_ratio >= min_fill_ratio)


def group_scores(scores: list[BubbleScore]) -> dict[str, list[BubbleScore]]:
    grouped: dict[str, list[BubbleScore]] = {}
    for score in scores:
        grouped.setdefault(score.bubble.question, []).append(score)
    return grouped


def baseline_fill_ratio(question_scores: list[BubbleScore], baseline_count: int = DEFAULT_BASELINE_COUNT) -> float:
    ratios = sorted(score.fill_ratio for score in question_scores)
    if not ratios:
        return 0.0
    baseline_count = max(1, baseline_count)
    if len(ratios) <= 2:
        baseline_values = ratios[:1]
    else:
        baseline_values = ratios[: min(baseline_count, len(ratios) - 2)]
    return float(np.median(baseline_values))


def classify_question_marks(
    question_scores: list[BubbleScore],
    relative_fill_delta: float = DEFAULT_RELATIVE_FILL_DELTA,
    min_choice_gap: float = DEFAULT_MIN_CHOICE_GAP,
    baseline_count: int = DEFAULT_BASELINE_COUNT,
) -> tuple[str, list[BubbleScore], BubbleScore | None, float, float, float]:
    if not question_scores:
        return "blank", [], None, 0.0, 0.0, 0.0

    ranked = sorted(question_scores, key=lambda score: score.fill_ratio, reverse=True)
    best = ranked[0]
    second_ratio = ranked[1].fill_ratio if len(ranked) > 1 else 0.0
    baseline = baseline_fill_ratio(question_scores, baseline_count)
    fill_delta = best.fill_ratio - baseline
    choice_gap = best.fill_ratio - second_ratio

    if fill_delta < relative_fill_delta:
        return "blank", [], best, baseline, fill_delta, choice_gap
    if choice_gap < min_choice_gap:
        selected = [
            score
            for score in ranked
            if best.fill_ratio - score.fill_ratio < min_choice_gap
            and score.fill_ratio - baseline >= relative_fill_delta
        ]
        return "multiple", selected or ranked[:2], best, baseline, fill_delta, choice_gap
    return "single", [best], best, baseline, fill_delta, choice_gap


def apply_relative_fill_flags(
    scores: list[BubbleScore],
    relative_fill_delta: float = DEFAULT_RELATIVE_FILL_DELTA,
    min_choice_gap: float = DEFAULT_MIN_CHOICE_GAP,
    baseline_count: int = DEFAULT_BASELINE_COUNT,
) -> list[BubbleScore]:
    selected = {
        (score.bubble.question, score.bubble.choice)
        for question_scores in group_scores(scores).values()
        for score in classify_question_marks(
            question_scores,
            relative_fill_delta,
            min_choice_gap,
            baseline_count,
        )[1]
    }
    return [
        BubbleScore(
            bubble=score.bubble,
            fill_ratio=score.fill_ratio,
            filled=(score.bubble.question, score.bubble.choice) in selected,
        )
        for score in scores
    ]


def grade_questions(
    grouped: dict[str, list[BubbleScore]],
    answer_key: dict[str, str],
    relative_fill_delta: float = DEFAULT_RELATIVE_FILL_DELTA,
    min_choice_gap: float = DEFAULT_MIN_CHOICE_GAP,
    baseline_count: int = DEFAULT_BASELINE_COUNT,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for question in sorted(grouped.keys(), key=lambda value: int(value) if value.isdigit() else value):
        question_scores = sorted(grouped[question], key=lambda score: score.bubble.choice)
        mark_status, filled, strongest, _baseline, _fill_delta, _choice_gap = classify_question_marks(
            question_scores,
            relative_fill_delta,
            min_choice_gap,
            baseline_count,
        )
        selected = ";".join(score.bubble.choice for score in sorted(filled, key=lambda score: score.bubble.choice))
        displayed_answer = ""
        if mark_status == "single" and len(filled) == 1:
            displayed_answer = filled[0].bubble.choice
        elif mark_status == "multiple":
            displayed_answer = "x"
        expected = answer_key.get(question, "")
        is_correct = mark_status == "single" and len(filled) == 1 and filled[0].bubble.choice == expected

        results.append(
            {
                "question": question,
                "answer": displayed_answer,
                "selected_marks": selected,
                "expected": expected,
                "mark_status": mark_status,
                "correct": is_correct,
                "strongest_choice": strongest.bubble.choice if strongest else "",
                "strongest_fill_ratio": round(strongest.fill_ratio, 4) if strongest else 0.0,
                "all_fill_ratios": ";".join(
                    f"{score.bubble.choice}:{score.fill_ratio:.4f}" for score in question_scores
                ),
            }
        )
    return results


def write_results(path: Path, results: list[dict[str, object]]) -> None:
    fieldnames = [
        "question",
        "answer",
        "selected_marks",
        "expected",
        "mark_status",
        "correct",
        "strongest_choice",
        "strongest_fill_ratio",
        "all_fill_ratios",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def draw_annotation(
    image: np.ndarray,
    scores: list[BubbleScore],
    correct_answers: dict[str, str],
) -> np.ndarray:
    annotated = image.copy()
    if len(annotated.shape) == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

    for score in scores:
        bubble = score.bubble
        correct_choice = correct_answers.get(bubble.question)
        if score.filled and bubble.choice == correct_choice:
            color = (0, 160, 0)
        elif score.filled:
            color = (0, 0, 220)
        else:
            color = (220, 110, 0)

        cv2.circle(annotated, (bubble.x, bubble.y), bubble.radius, color, 2)
        cv2.putText(
            annotated,
            f"{bubble.question}{bubble.choice}:{score.fill_ratio:.2f}",
            (bubble.x - bubble.radius, bubble.y - bubble.radius - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated


def write_summary_csv(path: Path, summary: dict[str, object]) -> None:
    fieldnames = [
        "student_id",
        "correct_count",
        "question_count",
        "score_percent",
        "image",
        "student_id_crop",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({name: summary.get(name, "") for name in fieldnames})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grade a fixed-coordinate mark sheet image.")
    parser.add_argument("--image", required=True, type=Path, help="Scanned sheet image path.")
    parser.add_argument("--layout", type=Path, help="Bubble coordinate CSV path.")
    parser.add_argument("--answer-key", required=True, type=Path, help="Answer key CSV path.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for grading outputs.")
    parser.add_argument(
        "--sheet-format",
        choices=["layout", "aiueokaki"],
        default="layout",
        help="Use 'aiueokaki' to detect this sheet's answer table from scan lines.",
    )
    parser.add_argument("--student-id", default="", help="Student ID to include in outputs.")
    parser.add_argument("--pdf-page", type=int, default=1, help="PDF page number to grade when --image is a PDF.")
    parser.add_argument("--pdf-dpi", type=int, default=200, help="DPI used to render PDF input.")
    parser.add_argument(
        "--pdf-rotation",
        default="auto",
        choices=["auto", "0", "90", "180", "270"],
        help="Clockwise rotation used to render PDF input.",
    )
    parser.add_argument("--dark-threshold", type=int, default=120, help="Pixels below this are dark.")
    parser.add_argument("--min-fill-ratio", type=float, default=0.28, help="Dark-pixel ratio required.")
    parser.add_argument(
        "--relative-fill-delta",
        type=float,
        default=DEFAULT_RELATIVE_FILL_DELTA,
        help="Best choice must exceed the per-question blank baseline by this ratio.",
    )
    parser.add_argument(
        "--min-choice-gap",
        type=float,
        default=DEFAULT_MIN_CHOICE_GAP,
        help="Best choice must exceed the second choice by this ratio for a single mark.",
    )
    parser.add_argument(
        "--bubble-mask-scale",
        type=float,
        default=DEFAULT_BUBBLE_MASK_SCALE,
        help="Fraction of each bubble radius used for dark-pixel scoring.",
    )
    parser.add_argument(
        "--baseline-count",
        type=int,
        default=DEFAULT_BASELINE_COUNT,
        help="Number of low-fill choices used to estimate the per-question blank baseline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fixed_layout = read_layout(args.layout) if args.layout else []
    if args.sheet_format == "layout" and not fixed_layout:
        raise ValueError("--layout is required when --sheet-format layout")

    orientation_layout = fixed_layout or read_layout(
        Path(__file__).parent / "sample" / "layout_answer_sheet_aiueokaki.csv"
    )
    image, applied_pdf_rotation = read_image(
        args.image,
        args.pdf_page,
        args.pdf_dpi,
        args.pdf_rotation,
        orientation_layout,
        args.dark_threshold,
    )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bubbles = detect_aiueokaki_layout(image) if args.sheet_format == "aiueokaki" else fixed_layout
    answer_key = read_answer_key(args.answer_key)
    scores = [
        score_bubble(gray, bubble, args.dark_threshold, args.min_fill_ratio, args.bubble_mask_scale)
        for bubble in bubbles
    ]
    results = grade_questions(
        group_scores(scores),
        answer_key,
        args.relative_fill_delta,
        args.min_choice_gap,
        args.baseline_count,
    )
    annotated_scores = apply_relative_fill_flags(
        scores,
        args.relative_fill_delta,
        args.min_choice_gap,
        args.baseline_count,
    )

    correct_count = sum(1 for row in results if row["correct"])
    student_id_crop = crop_student_id(image, args.output_dir)
    summary = {
        "image": str(args.image),
        "layout": str(args.layout) if args.layout else None,
        "sheet_format": args.sheet_format,
        "answer_key": str(args.answer_key),
        "pdf_page": args.pdf_page if args.image.suffix.lower() == ".pdf" else None,
        "pdf_dpi": args.pdf_dpi if args.image.suffix.lower() == ".pdf" else None,
        "pdf_rotation": applied_pdf_rotation if args.image.suffix.lower() == ".pdf" else None,
        "student_id": args.student_id,
        "student_id_crop": student_id_crop,
        "question_count": len(results),
        "correct_count": correct_count,
        "score_percent": round((correct_count / len(results)) * 100, 2) if results else 0,
        "dark_threshold": args.dark_threshold,
        "min_fill_ratio": args.min_fill_ratio,
        "relative_fill_delta": args.relative_fill_delta,
        "min_choice_gap": args.min_choice_gap,
        "bubble_mask_scale": args.bubble_mask_scale,
        "baseline_count": args.baseline_count,
    }

    write_results(args.output_dir / "results.csv", results)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    annotated = draw_annotation(image, annotated_scores, answer_key)
    cv2.imwrite(str(args.output_dir / "annotated.png"), annotated)
    write_summary_csv(args.output_dir / "summary.csv", summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
