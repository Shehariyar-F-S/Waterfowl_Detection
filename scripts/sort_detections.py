import os
import random
import shutil
from ultralytics import YOLO
import cv2
import numpy as np
from glob import glob

# ===========================
# CONFIGURATION
# ===========================
BASE_DIR = "/Users/shehariyarfs/Desktop/MAI./CV/Assignment_1/Waterfowl_Detection"
MODEL_PATH = os.path.join(BASE_DIR, "runs/waterfowl_training/yolov8s_waterfowl/weights/best.pt")
TEST_DIR = os.path.join(BASE_DIR, "data/test/images")
OUTPUT_DIR = os.path.join(BASE_DIR, "runs/visualizations")

# ===========================
# CLEAN PREVIOUS RUNS
# ===========================
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("🧹 Cleared previous visualizations folder.")

# ===========================
# RUN INFERENCE
# ===========================
print("🔍 Running inference on test set...")
model = YOLO(MODEL_PATH)

results = model.predict(
    source=TEST_DIR,
    save=True,
    save_txt=True,
    conf=0.4,
    iou=0.5,
    imgsz=640,
    project=OUTPUT_DIR,
    name="detections",
    exist_ok=True
)

det_dir = os.path.join(OUTPUT_DIR, "detections")
txt_dir = os.path.join(det_dir, "labels")

print(f"✅ Inference complete! Results saved to:\n   {det_dir}")

# ===========================
# DETECTION CLASSIFICATION
# ===========================
print("\n📊 Categorizing examples...")

# Get all test images
all_test_images = [os.path.basename(f) for f in glob(os.path.join(TEST_DIR, "*.jpg"))]

# Get detected images
detected_labels = [f.replace(".txt", ".jpg") for f in os.listdir(txt_dir) if f.endswith(".txt")]

# Identify false negatives (no detections)
false_negatives = [img for img in all_test_images if img not in detected_labels]

# Categorize detections
true_positives, false_positives = [], []

for lf in os.listdir(txt_dir):
    if not lf.endswith(".txt"):
        continue

    with open(os.path.join(txt_dir, lf), "r") as file:
        lines = file.readlines()
    count = len(lines)
    img_name = lf.replace(".txt", ".jpg")
    img_path = os.path.join(det_dir, img_name)

    if not os.path.exists(img_path):
        continue

    if count >= 3:
        true_positives.append(img_path)
    else:
        false_positives.append(img_path)

# Random samples (3 each)
def sample_images(lst, n=3):
    return random.sample(lst, min(len(lst), n))

tp_samples = sample_images(true_positives)
fp_samples = sample_images(false_positives)
fn_samples = sample_images([os.path.join(TEST_DIR, f) for f in false_negatives])

# ===========================
# COPY SELECTED EXAMPLES
# ===========================
for folder in ["true_positives", "false_positives", "false_negatives"]:
    os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

def copy_images(file_list, dest_dir):
    for f in file_list:
        if os.path.exists(f):
            shutil.copy(f, dest_dir)

copy_images(tp_samples, os.path.join(OUTPUT_DIR, "true_positives"))
copy_images(fp_samples, os.path.join(OUTPUT_DIR, "false_positives"))
copy_images(fn_samples, os.path.join(OUTPUT_DIR, "false_negatives"))

print(f"""
✅ Categorization complete!
   • True Positives: {len(tp_samples)}
   • False Positives: {len(fp_samples)}
   • False Negatives: {len(fn_samples)}
""")

# ===========================
# COLLAGE GENERATION
# ===========================
def create_collage(image_paths, title, save_path, width=3):
    if len(image_paths) == 0:
        print(f"⚠️ No images found for {title}, skipping collage.")
        return

    imgs = []
    for path in image_paths:
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, (400, 400))
            imgs.append(img)

    if len(imgs) == 0:
        return

    # Fill grid with blank if fewer images
    while len(imgs) < width:
        imgs.append(np.zeros_like(imgs[0]))

    row = np.hstack(imgs[:width])
    collage = row

    # Add title banner
    banner = np.zeros((60, collage.shape[1], 3), dtype=np.uint8)
    cv2.putText(banner, title, (40, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    collage = np.vstack([banner, collage])

    cv2.imwrite(save_path, collage)
    print(f"🖼️ Collage saved: {save_path}")

# Create collages for each category
create_collage(tp_samples, "✅ TRUE POSITIVES", os.path.join(OUTPUT_DIR, "collage_true_positives.jpg"))
create_collage(fp_samples, "❌ FALSE POSITIVES", os.path.join(OUTPUT_DIR, "collage_false_positives.jpg"))
create_collage(fn_samples, "⚠️ FALSE NEGATIVES", os.path.join(OUTPUT_DIR, "collage_false_negatives.jpg"))

print("\n🎯 Visualization + Collage generation complete!")
print(f"📁 Check everything inside: {OUTPUT_DIR}")
