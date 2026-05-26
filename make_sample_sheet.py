from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


QUESTIONS = {
    "1": "B",
    "2": "D",
    "3": "A",
    "4": "C",
    "5": "B",
}
FILLED = {
    "1": "B",
    "2": "C",
    "3": "A",
    "4": "C",
    "5": "D",
}
CHOICES = ["A", "B", "C", "D"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create sample mark sheet files.")
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    width, height = 620, 560
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    layout_rows: list[dict[str, object]] = []

    cv2.putText(image, "Sample Mark Sheet", (60, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    cv2.putText(image, "Fill one bubble per question", (60, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)

    radius = 16
    start_y = 170
    for index, question in enumerate(QUESTIONS.keys(), start=1):
        y = start_y + (index - 1) * 68
        cv2.putText(image, f"Q{question}", (75, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        for choice_index, choice in enumerate(CHOICES):
            x = 190 + choice_index * 82
            layout_rows.append({"question": question, "choice": choice, "x": x, "y": y, "radius": radius})
            cv2.circle(image, (x, y), radius, (0, 0, 0), 2)
            cv2.putText(image, choice, (x - 6, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
            if FILLED[question] == choice:
                cv2.circle(image, (x, y), radius - 4, (20, 20, 20), -1)

    with (args.output_dir / "layout.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "choice", "x", "y", "radius"])
        writer.writeheader()
        writer.writerows(layout_rows)

    with (args.output_dir / "answer_key.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "answer"])
        writer.writeheader()
        for question, answer in QUESTIONS.items():
            writer.writerow({"question": question, "answer": answer})

    cv2.imwrite(str(args.output_dir / "sample_filled.png"), image)
    print(args.output_dir / "sample_filled.png")


if __name__ == "__main__":
    main()
