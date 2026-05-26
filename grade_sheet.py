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
        values.append(score_bubble(gray, bubble, dark_threshold, min_fill_ratio=1.0).fill_ratio)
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


def detect_aiueokaki_layout(image: np.ndarray, radius: int = 24) -> list[Bubble]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = gray < 150

    col_counts = dark.sum(axis=0)
    row_counts = dark.sum(axis=1)
    x_lines = grouped_line_centers(col_counts, threshold=180)
    y_lines = grouped_line_centers(row_counts, threshold=250)

    # The answer table has eight equally spaced vertical boundaries around seven choices.
    best_x = find_regular_sequence(x_lines, length=8, min_gap=150, max_gap=230, max_error=25)

    # The ten question rows have eleven equally spaced horizontal boundaries.
    best_y = find_regular_sequence(y_lines, length=11, min_gap=55, max_gap=95, max_error=18)

    if len(best_x) != 8 or len(best_y) != 11:
        raise ValueError(
            "Could not detect the アイウエオカキ answer table. "
            "Try using the fixed layout CSV or a clearer scan."
        )

    x_centers = [(best_x[i] + best_x[i + 1]) // 2 for i in range(7)]
    y_centers = [(best_y[i] + best_y[i + 1]) // 2 for i in range(10)]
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


def score_bubble(gray: np.ndarray, bubble: Bubble, dark_threshold: int, min_fill_ratio: float) -> BubbleScore:
    height, width = gray.shape[:2]
    x0 = max(0, bubble.x - bubble.radius)
    y0 = max(0, bubble.y - bubble.radius)
    x1 = min(width, bubble.x + bubble.radius + 1)
    y1 = min(height, bubble.y + bubble.radius + 1)

    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        raise ValueError(f"Bubble is outside the image: {bubble}")

    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - bubble.x) ** 2 + (yy - bubble.y) ** 2 <= bubble.radius**2
    dark = roi[mask] < dark_threshold
    fill_ratio = float(np.count_nonzero(dark) / np.count_nonzero(mask))
    return BubbleScore(bubble=bubble, fill_ratio=fill_ratio, filled=fill_ratio >= min_fill_ratio)


def group_scores(scores: list[BubbleScore]) -> dict[str, list[BubbleScore]]:
    grouped: dict[str, list[BubbleScore]] = {}
    for score in scores:
        grouped.setdefault(score.bubble.question, []).append(score)
    return grouped


def grade_questions(
    grouped: dict[str, list[BubbleScore]],
    answer_key: dict[str, str],
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for question in sorted(grouped.keys(), key=lambda value: int(value) if value.isdigit() else value):
        question_scores = sorted(grouped[question], key=lambda score: score.bubble.choice)
        filled = [score for score in question_scores if score.filled]
        strongest = max(question_scores, key=lambda score: score.fill_ratio)
        selected = ";".join(score.bubble.choice for score in filled)
        mark_status = "blank"
        displayed_answer = ""
        if len(filled) == 1:
            mark_status = "single"
            displayed_answer = filled[0].bubble.choice
        elif len(filled) > 1:
            mark_status = "multiple"
            displayed_answer = "x"
        expected = answer_key.get(question, "")
        is_correct = len(filled) == 1 and filled[0].bubble.choice == expected

        results.append(
            {
                "question": question,
                "answer": displayed_answer,
                "selected_marks": selected,
                "expected": expected,
                "mark_status": mark_status,
                "correct": is_correct,
                "strongest_choice": strongest.bubble.choice,
                "strongest_fill_ratio": round(strongest.fill_ratio, 4),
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
        score_bubble(gray, bubble, args.dark_threshold, args.min_fill_ratio)
        for bubble in bubbles
    ]
    results = grade_questions(group_scores(scores), answer_key)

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
    }

    write_results(args.output_dir / "results.csv", results)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    annotated = draw_annotation(image, scores, answer_key)
    cv2.imwrite(str(args.output_dir / "annotated.png"), annotated)
    write_summary_csv(args.output_dir / "summary.csv", summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
