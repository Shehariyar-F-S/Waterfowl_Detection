import os
import shutil
import pandas as pd
from PIL import Image
import random
from glob import glob

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = "/Users/shehariyarfs/Desktop/MAI./CV/46k66mz9sz-2/00_UAV-derived Thermal Waterfowl Dataset/00_UAV-derived Waterfowl Thermal Imagery Dataset/01_Thermal Images and Ground Truth (used for detector training and testing)"

POS_IMG_DIR = os.path.join(BASE_DIR, "01_Posistive Image")
NEG_IMG_DIR = os.path.join(BASE_DIR, "03_Negative Images")
CSV_PATH = os.path.join(BASE_DIR, "02_Groundtruth Label for Positive Images", "Bounding Box Label.csv")

IMAGE_ALL_DIR = "data/images/all"
LABEL_ALL_DIR = "data/labels/all"

SPLIT_DIRS = {
    "train": "data/train",
    "val": "data/val",
    "test": "data/test",
}

SEED = 42  # reproducible splits
random.seed(SEED)

# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def clean_dir(path):
    """Remove and recreate a directory safely."""
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def convert_tif_to_jpg(src, dst):
    os.makedirs(dst, exist_ok=True)
    count = 0
    for file in os.listdir(src):
        if file.lower().endswith(".tif"):
            src_path = os.path.join(src, file)
            dst_path = os.path.join(dst, file.replace(".tif", ".jpg"))
            try:
                Image.open(src_path).convert("RGB").save(dst_path, "JPEG")
                count += 1
            except Exception as e:
                print(f"⚠️ Could not convert {file}: {e}")
    print(f"✔ Converted {count} images from {src}")


def generate_labels():
    print("\n📄 Generating YOLO labels...")

    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip() for c in df.columns]

    # Rename columns to consistent style
    col_map = {
        'imageFilename': 'filename',
        'x(column)': 'x_min',
        'y(row)': 'y_min',
        'width': 'width',
        'height': 'height',
    }
    df = df.rename(columns=col_map)

    # Clean data
    df = df.dropna(subset=['filename', 'x_min', 'y_min', 'width', 'height'])
    for c in ['x_min', 'y_min', 'width', 'height']:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna()

    print("First 5 rows:")
    print(df.head())

    label_count = 0
    for filename, group in df.groupby("filename"):
        jpg_name = filename.replace(".tif", ".jpg").replace(".TIF", ".jpg")
        img_path = os.path.join(IMAGE_ALL_DIR, jpg_name)
        if not os.path.exists(img_path):
            continue

        # Get image dimensions
        with Image.open(img_path) as im:
            w_img, h_img = im.size

        # Ensure label directory exists
        os.makedirs(LABEL_ALL_DIR, exist_ok=True)
        out_label = os.path.join(LABEL_ALL_DIR, jpg_name.replace(".jpg", ".txt"))

        with open(out_label, "w") as f:
            for _, row in group.iterrows():
                xc = (row["x_min"] + row["width"] / 2) / w_img
                yc = (row["y_min"] + row["height"] / 2) / h_img
                ww = row["width"] / w_img
                hh = row["height"] / h_img
                f.write(f"0 {xc:.6f} {yc:.6f} {ww:.6f} {hh:.6f}\n")
                label_count += 1

    print(f"✔ Label generation complete ({label_count} total boxes).")


def remove_empty_labels():
    """Delete empty label files with 0 boxes."""
    removed = 0
    for file in os.listdir(LABEL_ALL_DIR):
        path = os.path.join(LABEL_ALL_DIR, file)
        if os.path.getsize(path) == 0:
            os.remove(path)
            removed += 1
    print(f"🧹 Removed {removed} empty label files.")


def split_dataset():
    print("\n📦 Splitting dataset...")

    img_files = sorted(glob(os.path.join(IMAGE_ALL_DIR, "*.jpg")))
    random.shuffle(img_files)

    n = len(img_files)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    n_test = n - n_train - n_val

    splits = {
        "train": img_files[:n_train],
        "val": img_files[n_train:n_train+n_val],
        "test": img_files[n_train+n_val:],
    }

    # Create split directories
    for split in SPLIT_DIRS.values():
        clean_dir(os.path.join(split, "images"))
        clean_dir(os.path.join(split, "labels"))

    # Move files
    for split, files in splits.items():
        img_dst = os.path.join(SPLIT_DIRS[split], "images")
        lbl_dst = os.path.join(SPLIT_DIRS[split], "labels")

        for img in files:
            basename = os.path.basename(img)
            shutil.copy(img, os.path.join(img_dst, basename))

            lbl_src = os.path.join(LABEL_ALL_DIR, basename.replace(".jpg", ".txt"))
            if os.path.exists(lbl_src):
                shutil.copy(lbl_src, os.path.join(lbl_dst, basename.replace(".jpg", ".txt")))

    print(f"✔ Split complete: train={n_train}, val={n_val}, test={n_test}")


# ============================================================
# PIPELINE EXECUTION
# ============================================================

print("\n🚀 Starting dataset preparation...")

clean_dir("data")  # fully resets dataset
clean_dir(IMAGE_ALL_DIR)
clean_dir(LABEL_ALL_DIR)

print("\n🔄 Converting .tif → .jpg ...")
convert_tif_to_jpg(POS_IMG_DIR, IMAGE_ALL_DIR)
convert_tif_to_jpg(NEG_IMG_DIR, IMAGE_ALL_DIR)

generate_labels()
remove_empty_labels()
split_dataset()

# SUMMARY
train_n = len(glob("data/train/images/*.jpg"))
val_n = len(glob("data/val/images/*.jpg"))
test_n = len(glob("data/test/images/*.jpg"))
labels_n = len(glob(os.path.join(LABEL_ALL_DIR, "*.txt")))

print("\n📊 FINAL DATASET SUMMARY:")
print(f"   Train: {train_n}")
print(f"   Val:   {val_n}")
print(f"   Test:  {test_n}")
print(f"   Total label files: {labels_n}")

print("\n🎉 Dataset preparation completed successfully!")
