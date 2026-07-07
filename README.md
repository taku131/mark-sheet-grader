# Mark Sheet Grader

Paper mark sheets can be graded from scanned PDFs/images, and an experimental browser camera
prototype is included for smartphone use.

This repository contains two approaches:

- `grade_sheet.py`: stable PDF/image grading for scanned sheets.
- `realtime-ar/`: browser prototype for camera-based grading.

## Files

- `grade_sheet.py`: Grades one scanned image.
- `make_sample_sheet.py`: Creates a sample sheet image for testing.
- `sample/layout.csv`: Bubble coordinates.
- `sample/answer_key.csv`: Correct answers.

## Quick Start

From the repository root:

```powershell
python .\make_sample_sheet.py --output-dir .\sample
python .\grade_sheet.py `
  --image .\sample\sample_filled.png `
  --layout .\sample\layout.csv `
  --answer-key .\sample\answer_key.csv `
  --output-dir .\outputs
```

Outputs:

- `results.csv`: Per-question grading results.
- `summary.json`: Total score and settings.
- `annotated.png`: Visual check image. Green means selected and correct, red means selected and wrong, blue means unselected.

## Layout CSV

Each row is one bubble.

```csv
question,choice,x,y,radius
1,A,220,180,16
1,B,280,180,16
1,C,340,180,16
1,D,400,180,16
```

Coordinates are pixel positions in the scanned image. Use the same scan resolution every time.

## Answer Key CSV

```csv
question,answer
1,B
2,D
```

## How It Judges a Bubble

For each bubble circle, the script counts dark pixels. If the dark-pixel ratio is at least `--min-fill-ratio`, the bubble is treated as filled.

Default:

```powershell
--dark-threshold 120 --min-fill-ratio 0.28
```

If pencil marks are light, increase `--dark-threshold` or lower `--min-fill-ratio`.
If printed outlines are being detected as filled, lower `--dark-threshold` or raise `--min-fill-ratio`.

## Your アイウエオカキ Sheet

The provided PDF was rendered at 200 DPI and converted into this coordinate file:

- `sample/layout_answer_sheet_aiueokaki.csv`

It has 10 questions and 7 choices:

```text
ア, イ, ウ, エ, オ, カ, キ
```

Fill in the correct answers here before grading:

- `sample/answer_key_aiueokaki_template.csv`

Example:

```csv
question,answer
1,ア
2,ウ
3,キ
```

Write the correct answers in the answer key CSV. For example, open
`sample/answer_key_aiueokaki_template.csv` in Excel and enter one choice per row:

```csv
question,answer
1,イ
2,ウ
3,ア
4,キ
5,オ
6,エ
7,カ
8,ア
9,ウ
10,キ
```

Grade a scanned PDF or image. For this sheet, `--sheet-format aiueokaki` detects the table
position from the scan, and `--pdf-rotation auto` rotates the page so the name and title area
are at the upper left:

```powershell
python .\grade_sheet.py `
  --image "C:\path\to\scanned_answer.pdf" `
  --sheet-format aiueokaki `
  --answer-key .\sample\answer_key_aiueokaki_template.csv `
  --student-id "B123456" `
  --output-dir .\outputs\student001 `
  --pdf-page 1 `
  --pdf-dpi 200 `
  --pdf-rotation auto `
  --min-fill-ratio 0.18
```

PDF input needs:

```powershell
python -m pip install pypdfium2
```

Outputs for this sheet:

- `results.csv`: question-by-question result. If multiple choices are filled, `answer` is `x`
  and `mark_status` is `multiple`.
- `summary.csv`: student ID and total score. This is the "which student got which score" file.
- `summary.json`: same summary in JSON.
- `annotated.png`: visual check image.
- `student_id_crop.png`: cropped student ID box from the scan.

The current sheet has a handwritten student ID box, not digit bubbles. The script saves the
student ID crop for checking, and writes the value passed with `--student-id` to `summary.csv`.
For fully automatic student ID scanning, the sheet should be changed to a digit-bubble format.

## Batch Grade All Students

Use `batch_grade_sheets.py` when student IDs are not needed and you want a score written in the
upper-right corner of each scanned page. It gives 1 point per question.

If the scans are separate PDF/image files in one folder:

```powershell
py -3.12 .\batch_grade_sheets.py `
  --input ".\student_scans" `
  --answer-key ".\sample\answer_key_aiueokaki_template.csv" `
  --output-dir ".\outputs\batch_scored"
```

If all students are in one multi-page PDF:

```powershell
py -3.12 .\batch_grade_sheets.py `
  --input ".\student_scans\all_students.pdf" `
  --pdf-pages all `
  --answer-key ".\sample\answer_key_aiueokaki_template.csv" `
  --output-dir ".\outputs\batch_scored"
```

Outputs:

- `summary.csv`: one row per scanned page with score and output file paths.
- `scored_pdf/`: one PDF per page with the score printed in the upper-right corner.
- `scored_png/`: PNG versions of the scored pages for quick checking.
- `annotated/`: mark-detection check images.
- `results/`: question-by-question grading CSV files.
- `all_scored.pdf`: one combined PDF containing all scored pages.

The default score label is `correct/total`, for example `8/10`. To change it:

```powershell
py -3.12 .\batch_grade_sheets.py `
  --input ".\student_scans" `
  --score-label "{correct} / {total}"
```

## Realtime AR Prototype

An experimental browser version is in:

- `realtime-ar/`

It shows a camera view and overlays the score on top of the sheet area. See:

- `realtime-ar/README.md`

## Current Assumption

For `--sheet-format aiueokaki`, the script detects the answer table lines and tolerates normal
scanner or camera shifts. Very strong perspective distortion, heavy shadows, or cropped table
edges can still break detection.
