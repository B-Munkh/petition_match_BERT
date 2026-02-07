import os
from pdf2image import convert_from_path

# Path to your PDF
pdf_path = "Manifesto/2024_man_muriinhutulbur.pdf"

# Output folder
output_folder = "output_pages"
os.makedirs(output_folder, exist_ok=True)

# Convert pages starting from page 16
images = convert_from_path(pdf_path, first_page=16)

# Save images in the output folder
for i, img in enumerate(images, start=16):
    img.save(os.path.join(output_folder, f'page_{i}.png'))
