# Realtime AR Mark Sheet Grader

Browser prototype for showing mark-sheet scores over a camera view.

## Run

From this folder:

```powershell
python -m http.server 8765 --bind 127.0.0.1
```

Open:

```text
http://127.0.0.1:8765/
```

Click `カメラ開始`, then place the sheet inside the green guide frame.

## How To Use

1. Enter the answer key in the right panel.
2. Enter the student ID manually.
3. Adjust `塗り判定` if marks are too light or too sensitive.
4. Use `CSV` to download the current score.

The prototype uses the current 10-question, 7-choice sheet:

```text
ア イ ウ エ オ カ キ
```

## Important

This first AR version does not yet detect the paper corners. It assumes the sheet is aligned inside the green guide frame. That makes it good for a quick demo, but not yet robust enough for messy camera angles.

The next practical upgrade is corner-marker detection:

- Add black square markers or ArUco markers to the four corners of the sheet.
- Detect those markers in the camera image.
- Perspective-correct the sheet before grading.
- Draw the score back onto the original camera view.

## Smartphone Use

Phone browsers usually allow camera access only on secure pages.

Works:

- `http://127.0.0.1` on the same computer
- `https://...` hosted static page

Usually blocked:

- `http://PC-IP-address:8765` from a phone

For phone testing, host this static folder on an HTTPS site such as GitHub Pages, or run a local HTTPS server.

## GitHub Pages

1. Create a GitHub repository, for example `mark-sheet-grader-ar`.
2. Upload these files to the repository root:
   - `.nojekyll`
   - `index.html`
   - `styles.css`
   - `app.js`
   - `README.md`
3. Open repository `Settings` -> `Pages`.
4. Set `Build and deployment` to `Deploy from a branch`.
5. Select branch `main` and folder `/root`.
6. Open the published HTTPS URL from your phone.
