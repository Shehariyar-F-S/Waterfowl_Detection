import os
from ultralytics import YOLO

# ============================================================
# CONFIGURATION
# ============================================================
MODEL_PATH = "runs/waterfowl_training/yolov8s_waterfowl/weights/best.pt"
DATASET_YAML = "data/dataset.yaml"
DEVICE = "cpu"   

# ============================================================
# VALIDATION / TESTING
# ============================================================
print("\n🧪 Running Waterfowl Detection Model on TEST set...\n")

# Ensure files exist
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model weights not found at: {MODEL_PATH}")
if not os.path.exists(DATASET_YAML):
    raise FileNotFoundError(f"❌ Dataset YAML not found at: {DATASET_YAML}")

# Load model
model = YOLO(MODEL_PATH)

# Run evaluation on test split
results = model.val(
    data=DATASET_YAML,
    split="test",       # 👈 run on test set
    imgsz=640,
    device=DEVICE,
    save_json=True,     # export COCO-style results
    save_hybrid=True,   # saves predictions to txt for inspection
    save_conf=True,     # save confidences in output
    project="runs/waterfowl_testing",
    name="yolov8s_waterfowl_test",
    exist_ok=True
)

# ============================================================
# SUMMARY
# ============================================================
print("\n📊 TEST SET EVALUATION RESULTS:")
print(f"  • Precision: {results.results_dict['metrics/precision(B)']:.3f}")
print(f"  • Recall:    {results.results_dict['metrics/recall(B)']:.3f}")
print(f"  • mAP@50:    {results.box.map50:.3f}")
print(f"  • mAP@50-95: {results.box.map:.3f}")


print("\n✅ Results and predictions saved in:")
print("   → runs/waterfowl_testing/yolov8s_waterfowl_test/")
