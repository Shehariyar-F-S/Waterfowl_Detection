import os
from ultralytics import YOLO

# ============================================================
# TRAINING CONFIGURATION
# ============================================================

DATASET_YAML = "/Users/shehariyarfs/Desktop/MAI./CV/Assignment_1/Waterfowl_Detection/data/dataset.yaml"

MODEL = "yolov8s.pt"           # default model
RUN_DIR = "runs/waterfowl_training/yolov8s_waterfowl"   # folder where training saves
CHECKPOINT_PATH = os.path.join(RUN_DIR, "weights", "last.pt")

EPOCHS = 60
IMG_SIZE = 640
BATCH = 8
PATIENCE = 20
DEVICE = "cpu"

print("\n🚀 Starting Waterfowl Detection Training...\n")

# ============================================================
# CHECK DATASET FILE
# ============================================================

if not os.path.exists(DATASET_YAML):
    raise FileNotFoundError(f"❌ dataset.yaml not found at: {DATASET_YAML}")

print(f"✔ Using dataset: {DATASET_YAML}")
print(f"✔ Initial model: {MODEL}\n")

# ============================================================
# CHECK FOR RESUME
# ============================================================

resume_mode = False
if os.path.exists(CHECKPOINT_PATH):
    print(f"🔄 Found previous checkpoint → {CHECKPOINT_PATH}")
    print("👉 Resuming training from last epoch...\n")
    model = YOLO(CHECKPOINT_PATH)  # Load the last checkpoint
    resume_mode = True
else:
    print("✨ No previous checkpoint found — starting new training.\n")
    model = YOLO(MODEL)            # Start fresh


# ============================================================
# TRAIN MODEL
# ============================================================

results = model.train(
    data=DATASET_YAML,
    imgsz=IMG_SIZE,
    epochs=EPOCHS,
    batch=BATCH,
    device=DEVICE,
    patience=PATIENCE,
    resume=resume_mode,         # 🔥 enables automatic resume

    # TRAINING BOOSTS FOR THERMAL
    optimizer="AdamW",
    lr0=0.002,
    dropout=0.0,
    weight_decay=0.0005,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    mosaic=0.1,
    mixup=0.0,
    flipud=0.0,
    fliplr=0.5,

    workers=4,
    project="runs/waterfowl_training",
    name="yolov8s_waterfowl",
    exist_ok=True
)

print("\n🎉 Training completed successfully!")

if hasattr(model, "ckpt_path") and model.ckpt_path:
    print(f"📁 Best model saved at: {model.ckpt_path}")
else:
    print("📁 Training finished. Check your run folder for outputs.")
