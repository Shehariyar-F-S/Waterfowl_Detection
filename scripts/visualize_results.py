import os
import random
from ultralytics import YOLO
from PIL import Image

# ============================================
# CONFIGURATION
# ============================================
MODEL_PATH = "/Users/shehariyarfs/Desktop/MAI./CV/Assignment_1/Waterfowl_Detection/runs/waterfowl_training/yolov8s_waterfowl/weights/best.pt"
TEST_IMAGES = "/Users/shehariyarfs/Desktop/MAI./CV/Assignment_1/Waterfowl_Detection/data/test/images"
OUTPUT_DIR = "/Users/shehariyarfs/Desktop/MAI./CV/Assignment_1/Waterfowl_Detection/runs/visualizations"
NUM_SAMPLES = 5  # number of test images to visualize

# ============================================
# LOAD MODEL
# ============================================
print("🚀 Loading model...")
model = YOLO(MODEL_PATH)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================
# PICK RANDOM TEST IMAGES
# ============================================
all_images = [f for f in os.listdir(TEST_IMAGES) if f.endswith(('.jpg', '.png'))]
sample_images = random.sample(all_images, min(NUM_SAMPLES, len(all_images)))

# ============================================
# RUN PREDICTIONS
# ============================================
print(f"🔍 Running inference on {len(sample_images)} random test images...\n")

for img_name in sample_images:
    img_path = os.path.join(TEST_IMAGES, img_name)
    results = model.predict(source=img_path, conf=0.4, save=True, project=OUTPUT_DIR, name="detections", exist_ok=True)
    print(f"✅ Processed: {img_name}")

print("\n🎨 Visualization complete!")
print(f"📁 Check results in: {os.path.join(OUTPUT_DIR, 'detections')}")
