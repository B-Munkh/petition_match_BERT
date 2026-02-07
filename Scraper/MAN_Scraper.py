import os
import re
from PIL import Image
import pytesseract
import pandas as pd

# Path to images
image_dir = "Scraper/temp_images"  # ← change this
output_csv = "Scraper/MAN_img_scraped.csv"

def crop_main_content(image):
    width, height = image.size
    left = 130
    right = width - 130
    top = 130  # ← shifted from 200 to 130 to preserve section title
    bottom = height - 150
    return image.crop((left, top, right, bottom))

def natural_sort_key(name):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', name)]

# Get sorted .png files
image_files = sorted(
    [f for f in os.listdir(image_dir) if f.lower().endswith(".png")],
    key=natural_sort_key
)

# OCR result holder
lines_data = []
for img_file in image_files:
    img_path = os.path.join(image_dir, img_file)
    image = Image.open(img_path)
    cropped = crop_main_content(image).convert("L")
    text = pytesseract.image_to_string(cropped, lang="mon")

    for line in text.split("\n"):
        cleaned = line.strip()
        if cleaned:
            lines_data.append([cleaned])  # only keep text

# Save to CSV (no Page column)
df = pd.DataFrame(lines_data, columns=["Line"])
df.to_csv(output_csv, index=False, encoding="utf-8")
print(f"✅ Done. Text-only OCR saved to: {output_csv}")
