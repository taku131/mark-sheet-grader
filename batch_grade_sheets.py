from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL import JpegImagePlugin  # noqa: F401 - registers JPEG support used by Pillow's PDF writer

from grade_sheet import (
    DEFAULT_BASELINE_COUNT,
    DEFAULT_BUBBLE_MASK_SCALE,
    DEFAULT_MIN_CHOICE_GAP,
    DEFAULT_RELATIVE_FILL_DELTA,
    Bubble,
    apply_relative_fill_flags,
    detect_aiueokaki_layout,
    draw_annotation,
    grade_questions,
    group_scores,
    read_answer_key,
    read_image,
    read_layout,
    render_pdf_page,
    score_bubble,
    write_results,
)


PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class WorkItem:
    path: Path
    page: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch grade scanned answer sheets and write score-stamped files."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="A scanned PDF/image file or a directory containing scanned files.",
    )
    parser.add_argument(
        "--answer-key",
        default=Path("sample") / "answer_key_aiueokaki_template.csv",
        type=Path,
        help="Answer key CSV path.",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("outputs") / "batch_scored",
        type=Path,
        help="Directory for batch grading outputs.",
    )
    parser.add_argument(
        "--sheet-format",
        choices=["layout", "aiueokaki"],
        default="aiueokaki",
        help="Use 'aiueokaki' for the current 10-question, 7-choice sheet.",
    )
    parser.add_argument("--layout", type=Path, help="Bubble coordinate CSV path for --sheet-format layout.")
    parser.add_argument(
        "--pdf-pages",
        default="all",
        help="PDF pages to grade: 'all', a single page like '1', or a range like '1-30'.",
    )
    parser.add_argument("--pdf-dpi", type=int, default=200, help="DPI used to render PDF input.")
    parser.add_argument(
        "--pdf-rotation",
        default="auto",
        choices=["auto", "0", "90", "180", "270"],
        help="Clockwise rotation used to render PDF input.",
    )
    parser.add_argument("--dark-threshold", type=int, default=120, help="Pixels below this are dark.")
    parser.add_argument("--min-fill-ratio", type=float, default=0.18, help="Dark-pixel ratio required.")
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
    parser.add_argument(
        "--score-label",
        default="{correct}/{total}",
        help="Score text format. Available fields: correct, total, percent, file, page.",
    )
    parser.add_argument(
        "--combined-pdf",
        default="all_scored.pdf",
        help="Filename for one combined scored PDF. Use '' to skip.",
    )
    return parser.parse_args()


def pdf_page_count(path: Path) -> int:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise ImportError("PDF input requires pypdfium2. Install it with: py -3.12 -m pip install pypdfium2") from exc

    pdf = pdfium.PdfDocument(str(path))
    return len(pdf)


def parse_page_spec(spec: str, page_count: int) -> list[int]:
    if spec.lower() == "all":
        return list(range(1, page_count + 1))
    if "-" in spec:
        start_text, end_text = spec.split("-", 1)
        start = int(start_text)
        end = int(end_text)
        if start > end:
            raise ValueError(f"Invalid page range: {spec}")
        pages = list(range(start, end + 1))
    else:
        pages = [int(spec)]

    invalid = [page for page in pages if page < 1 or page > page_count]
    if invalid:
        raise ValueError(f"PDF page is out of range for {page_count} pages: {invalid[0]}")
    return pages


def collect_work_items(input_path: Path, pdf_pages: str) -> list[WorkItem]:
    if input_path.is_file():
        paths = [input_path]
    elif input_path.is_dir():
        paths = sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in PDF_SUFFIXES | IMAGE_SUFFIXES
        )
    else:
        raise FileNotFoundError(f"Input not found: {input_path}")

    work_items: list[WorkItem] = []
    for path in paths:
        suffix = path.suffix.lower()
        if suffix in PDF_SUFFIXES:
            for page in parse_page_spec(pdf_pages, pdf_page_count(path)):
                work_items.append(WorkItem(path=path, page=page))
        elif suffix in IMAGE_SUFFIXES:
            work_items.append(WorkItem(path=path, page=None))

    if not work_items:
        raise ValueError(f"No PDF/image files found in: {input_path}")
    return work_items


def unique_stem(item: WorkItem, seen: dict[str, int]) -> str:
    stem = item.path.stem
    if item.page is not None:
        stem = f"{stem}_p{item.page:03d}"
    count = seen.get(stem, 0)
    seen[stem] = count + 1
    if count:
        stem = f"{stem}_{count + 1}"
    return stem


def score_image(
    image: np.ndarray,
    bubbles: list[Bubble],
    answer_key: dict[str, str],
    sheet_format: str,
    dark_threshold: int,
    min_fill_ratio: float,
    relative_fill_delta: float,
    min_choice_gap: float,
    bubble_mask_scale: float,
    baseline_count: int,
) -> tuple[list[dict[str, object]], np.ndarray, int, int]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detected_bubbles = detect_aiueokaki_layout(image) if sheet_format == "aiueokaki" else bubbles
    scores = [
        score_bubble(gray, bubble, dark_threshold, min_fill_ratio, bubble_mask_scale)
        for bubble in detected_bubbles
    ]
    results = grade_questions(
        group_scores(scores),
        answer_key,
        relative_fill_delta,
        min_choice_gap,
        baseline_count,
    )
    correct_count = sum(1 for row in results if row["correct"])
    annotated_scores = apply_relative_fill_flags(
        scores,
        relative_fill_delta,
        min_choice_gap,
        baseline_count,
    )
    annotated = draw_annotation(image, annotated_scores, answer_key)
    return results, annotated, correct_count, len(results)


def orientation_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = gray < 190
    height, width = gray.shape[:2]
    expected = dark[int(height * 0.12) : int(height * 0.44), int(width * 0.03) : int(width * 0.32)]
    mirrored = dark[int(height * 0.56) : int(height * 0.88), int(width * 0.68) : int(width * 0.97)]
    return float(expected.mean() - mirrored.mean())


def grid_alignment_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = gray < 150
    row_score = np.sort(dark.sum(axis=1))[-30:].mean() / dark.shape[1]
    col_score = np.sort(dark.sum(axis=0))[-30:].mean() / dark.shape[0]
    return float(row_score + col_score)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    if angle == 0:
        return image
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), borderValue=(255, 255, 255))


def read_batch_image(
    path: Path,
    pdf_page: int,
    pdf_dpi: int,
    pdf_rotation: str,
    sheet_format: str,
    orientation_layout: list[Bubble],
    dark_threshold: int,
) -> np.ndarray:
    if path.suffix.lower() != ".pdf" or pdf_rotation != "auto" or sheet_format != "aiueokaki":
        image, _applied_rotation = read_image(
            path,
            pdf_page,
            pdf_dpi,
            pdf_rotation,
            orientation_layout,
            dark_threshold,
        )
        return image

    candidates: list[tuple[float, np.ndarray]] = []
    for rotation in (0, 90, 180, 270):
        base_image = render_pdf_page(path, pdf_page, pdf_dpi, rotation)
        for angle in (0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, -2.5, 2.5, -3.0, 3.0):
            image = rotate_image(base_image, angle)
            try:
                detect_aiueokaki_layout(image)
            except ValueError:
                continue
            score = orientation_score(image) + grid_alignment_score(image) * 0.02 - abs(angle) * 0.0002
            candidates.append((score, image))

    if candidates:
        return max(candidates, key=lambda item: item[0])[1]

    image, _applied_rotation = read_image(
        path,
        pdf_page,
        pdf_dpi,
        pdf_rotation,
        orientation_layout,
        dark_threshold,
    )
    return image


def draw_score(image: np.ndarray, label: str) -> np.ndarray:
    scored = image.copy()
    height, width = scored.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(1.8, width / 1500)
    thickness = max(4, int(round(scale * 2.2)))
    margin = max(35, int(width * 0.025))
    padding_x = max(24, int(width * 0.014))
    padding_y = max(18, int(width * 0.010))

    (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
    x0 = width - margin - text_w - padding_x * 2
    y0 = margin
    x1 = width - margin
    y1 = margin + text_h + baseline + padding_y * 2

    cv2.rectangle(scored, (x0, y0), (x1, y1), (255, 255, 255), -1)
    cv2.rectangle(scored, (x0, y0), (x1, y1), (0, 0, 220), thickness)
    cv2.putText(
        scored,
        label,
        (x0 + padding_x, y0 + padding_y + text_h),
        font,
        scale,
        (0, 0, 220),
        thickness,
        cv2.LINE_AA,
    )
    return scored


def write_png(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError(f"Could not encode PNG: {path}")
    path.write_bytes(encoded.tobytes())


def save_image_pdf(path: Path, image: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    pil_image.save(path)
    return pil_image


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "file",
        "page",
        "correct_count",
        "question_count",
        "score_percent",
        "scored_pdf",
        "scored_png",
        "annotated_png",
        "results_csv",
        "status",
        "error",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scored_pdf_dir = args.output_dir / "scored_pdf"
    scored_png_dir = args.output_dir / "scored_png"
    annotated_dir = args.output_dir / "annotated"
    results_dir = args.output_dir / "results"
    for directory in (scored_pdf_dir, scored_png_dir, annotated_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)

    fixed_layout = read_layout(args.layout) if args.layout else []
    if args.sheet_format == "layout" and not fixed_layout:
        raise ValueError("--layout is required when --sheet-format layout")

    orientation_layout = fixed_layout or read_layout(
        Path(__file__).parent / "sample" / "layout_answer_sheet_aiueokaki.csv"
    )
    answer_key = read_answer_key(args.answer_key)
    work_items = collect_work_items(args.input, args.pdf_pages)

    stems_seen: dict[str, int] = {}
    summary_rows: list[dict[str, object]] = []
    combined_pages: list[Image.Image] = []

    for item in work_items:
        stem = unique_stem(item, stems_seen)
        scored_pdf = scored_pdf_dir / f"{stem}_scored.pdf"
        scored_png = scored_png_dir / f"{stem}_scored.png"
        annotated_png = annotated_dir / f"{stem}_annotated.png"
        results_csv = results_dir / f"{stem}_results.csv"
        row: dict[str, object] = {
            "file": str(item.path),
            "page": item.page or "",
            "scored_pdf": str(scored_pdf),
            "scored_png": str(scored_png),
            "annotated_png": str(annotated_png),
            "results_csv": str(results_csv),
            "status": "ok",
            "error": "",
        }

        try:
            image = read_batch_image(
                item.path,
                item.page or 1,
                args.pdf_dpi,
                args.pdf_rotation,
                args.sheet_format,
                orientation_layout,
                args.dark_threshold,
            )
            results, annotated, correct_count, question_count = score_image(
                image,
                fixed_layout,
                answer_key,
                args.sheet_format,
                args.dark_threshold,
                args.min_fill_ratio,
                args.relative_fill_delta,
                args.min_choice_gap,
                args.bubble_mask_scale,
                args.baseline_count,
            )
            score_percent = round((correct_count / question_count) * 100, 2) if question_count else 0
            label = args.score_label.format(
                correct=correct_count,
                total=question_count,
                percent=score_percent,
                file=item.path.stem,
                page=item.page or "",
            )
            scored = draw_score(image, label)
            write_png(scored_png, scored)
            write_png(annotated_png, annotated)
            write_results(results_csv, results)
            pil_page = save_image_pdf(scored_pdf, scored)
            combined_pages.append(pil_page.convert("RGB"))

            row.update(
                {
                    "correct_count": correct_count,
                    "question_count": question_count,
                    "score_percent": score_percent,
                }
            )
        except Exception as exc:
            row.update(
                {
                    "correct_count": "",
                    "question_count": "",
                    "score_percent": "",
                    "status": "error",
                    "error": str(exc),
                }
            )

        summary_rows.append(row)

    if args.combined_pdf and combined_pages:
        combined_path = args.output_dir / args.combined_pdf
        first_page, rest_pages = combined_pages[0], combined_pages[1:]
        first_page.save(combined_path, save_all=True, append_images=rest_pages)

    write_summary(args.output_dir / "summary.csv", summary_rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ok_count = sum(1 for row in summary_rows if row["status"] == "ok")
    error_count = len(summary_rows) - ok_count
    print(json.dumps({"graded": ok_count, "errors": error_count, "output_dir": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
