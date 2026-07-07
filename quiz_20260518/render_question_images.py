from pathlib import Path

import fitz
from PIL import Image, ImageDraw


def main() -> None:
    base = Path(__file__).resolve().parent
    media = base / "media"
    media.mkdir(exist_ok=True)

    pdfs = sorted(
        base.glob("number*.pdf"),
        key=lambda path: int(path.stem.replace("number", "")),
    )
    for pdf in pdfs:
        number = int(pdf.stem.replace("number", ""))
        with fitz.open(pdf) as document:
            page = document[0]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False)
            output = media / f"question{number:02d}.png"
            pixmap.save(output)
            print(f"{pdf.name}: pages={document.page_count} -> {output.name} {pixmap.width}x{pixmap.height}")

    thumb_w = 360
    thumb_h = 270
    sheet = Image.new("RGB", (thumb_w * 2, (thumb_h + 34) * 5), "white")
    draw = ImageDraw.Draw(sheet)
    for index in range(10):
        image_path = media / f"question{index + 1:02d}.png"
        image = Image.open(image_path)
        image.thumbnail((thumb_w, thumb_h))
        row = index // 2
        col = index % 2
        x = col * thumb_w + (thumb_w - image.width) // 2
        y = row * (thumb_h + 34) + 24
        sheet.paste(image, (x, y))
        draw.text((col * thumb_w + 8, row * (thumb_h + 34) + 4), image_path.name, fill=(0, 0, 0))
    sheet.save(media / "question_contact_sheet.png")
    print("contact sheet -> question_contact_sheet.png")


if __name__ == "__main__":
    main()
