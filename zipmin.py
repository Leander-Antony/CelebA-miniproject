import zipfile
import os

zip_path = "img_align_celeba.zip"  # path to the downloaded zip
extract_dir = "celeba_subset"
n_images = 40000

os.makedirs(extract_dir, exist_ok=True)

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    # list of files inside the zip
    all_files = zip_ref.namelist()

    # filter for image files only (they’re usually inside img_align_celeba/)
    img_files = [f for f in all_files if f.endswith('.jpg')]

    # take only the first 25k
    subset = img_files[:n_images]

    for i, file in enumerate(subset, 1):
        zip_ref.extract(file, extract_dir)
        if i % 1000 == 0:
            print(f"Extracted {i}/{n_images}")
