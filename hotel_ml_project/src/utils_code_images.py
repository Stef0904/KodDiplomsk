from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


FILES_TO_EXPORT = [
    ("src/data.py", "01_data.png"),
    ("src/features.py", "02_features.png"),
    ("src/models.py", "03_models.png"),
    ("src/train.py", "04_train.png"),
    ("src/predict.py", "05_predict.png"),
]


def _get_mono_font(size: int = 16):
    # Pokušaj par standardnih monospace fontova
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


def code_to_image(code: str, out_path: str, font_size: int = 16, padding: int = 20, line_spacing: int = 6):
    font = _get_mono_font(font_size)

    lines = code.rstrip().splitlines() or [""]
    # izračunaj dimenzije
    dummy = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(dummy)

    widths = []
    heights = []
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        widths.append(bbox[2] - bbox[0])
        heights.append(bbox[3] - bbox[1])

    max_w = max(widths) if widths else 0
    line_h = (max(heights) if heights else font_size) + line_spacing
    img_w = max_w + 2 * padding
    img_h = line_h * len(lines) + 2 * padding

    img = Image.new("RGB", (img_w, img_h), "white")
    draw = ImageDraw.Draw(img)

    y = padding
    for ln in lines:
        draw.text((padding, y), ln, fill="black", font=font)
        y += line_h

    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def export_code_screenshots(project_root: str):
    out_dir = Path(project_root) / "reports" / "code_screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)

    for rel_path, out_name in FILES_TO_EXPORT:
        full = Path(project_root) / rel_path
        if not full.exists():
            continue
        code = full.read_text(encoding="utf-8")
        code_to_image(code, str(out_dir / out_name))

    # Bonus: napravi i 1 sliku sa uputstvom komandi
    commands = """# Komande za pokretanje (VS Code terminal)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1) Trening + evaluacija + izbor najboljeg + snimanje modela
python -m src.train --target "Broj nocenja"

# 2) Predikcija (tipičan workflow: u Excel dodaš novi mjesec i ostaviš target prazan)
python -m src.predict --target "Broj nocenja" --mode missing_target_last

# Alternativno: prihod
python -m src.train --target "Ukupan prihod"
python -m src.predict --target "Ukupan prihod" --mode missing_target_last
"""
    code_to_image(commands, str(out_dir / "00_commands.png"), font_size=16)
