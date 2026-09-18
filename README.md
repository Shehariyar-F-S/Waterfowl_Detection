# 🦆 Thermal Waterfowl Detection using YOLOv8

This project implements a **thermal image–based waterfowl detection model** using the **YOLOv8** architecture.   
The goal is to accurately detect waterfowl in UAV-derived thermal imagery following best practices in dataset preparation, model training, and evaluation.

---

## 📁 Project Structure

```
Waterfowl_Detection/
│
├── data/
│   ├── dataset.yaml                  # YOLO dataset configuration
│   ├── images/                       # Train/val/test images
│   └── labels/                       # YOLO label files
│
├── scripts/
│   ├── prepare_dataset.py            # Converts, cleans, and splits dataset
│   ├── train_waterfowl.py            # Training pipeline
│   ├── test_waterfowl.py             # Evaluation and testing
│   ├── visualize_results.py          # Generates and visualizes detections
|   ├── sort_detections.py            # Stores examples into visualization folders
│
├── runs/
│   ├── waterfowl_training/           # Training logs, weights
│   ├── waterfowl_testing/            # Evaluation results
│   ├── visualizations/               # Example detections (TP/FN/FP)
│   ├── waterfowl_testing             # Testing result metrics
│   ├── waterfowl_training            # Weights and result metrics
│   
├── best.pt                           # Final trained model weights
└── README.md                         # Project documentation
```

---

## 🚀 1. Overview

Thermal imagery offers robust detection performance in challenging environments, especially low light, night conditions, and high contrast heat signatures.This project explores **YOLOv8** for **thermal object detection** of waterfowl, trained and tested on the *UAV-Derived Thermal Waterfowl Dataset*.

The training pipeline includes:
- Automatic preprocessing and label generation
- Dataset cleaning (removal of empty labels)
- Stratified dataset splitting (train/val/test)
- Model training with YOLOv8 using optimized hyperparameters
- Performance evaluation and visualization

---

## ⚙️ 2. Training Pipeline

### 🔹 Step 1 – Dataset Preparation (`prepare_dataset.py`)
- Converts `.tif` images to `.jpg`
- Reads bounding box annotations from CSV
- Creates YOLO-format labels (`.txt`)
- Removes empty labels and corrupt images
- Splits dataset into:
  - 80% **train**
  - 10% **validation**
  - 10% **test**

**Command:**
```bash
python scripts/prepare_dataset.py
```

### 🔹 Step 2 – Model Training (`train_waterfowl.py`)
- Trains **YOLOv8s** on thermal images
- Uses **AdamW optimizer**, learning rate 0.002
- Disables color augmentations (thermal imagery)
- 50–60 epochs, 640×640 input size
- Early stopping and best-weight checkpointing enabled

**Command:**
```bash
python scripts/train_waterfowl.py
```

**Key Hyperparameters:**
| Parameter | Value | Notes |
|------------|--------|------|
| Model | YOLOv8s | Lightweight and fast |
| Optimizer | AdamW | Works well for thermal |
| Learning rate | 0.002 | Tuned for stability |
| Image size | 640 | Default YOLOv8 input |
| Epochs | 60 | Adjusted for convergence |
| Weight decay | 0.0005 | Regularization |
| FlipLR | 0.5 | Horizontal augmentation |

---

## 📊 3. Evaluation

### 🔹 Validation Results
| Metric | Value |
|--------|--------|
| Precision | 0.878 |
| Recall | 0.879 |
| mAP@50 | 0.910 |
| mAP@50–95 | 0.523 |

### 🔹 Test Results
| Metric | Value |
|--------|--------|
| Precision | **0.896** |
| Recall | **0.901** |
| mAP@50 | **0.935** |
| mAP@50–95 | **0.565** |

**Command:**
```bash
python scripts/test_waterfowl.py
```

---

## 🎨 4. Visualization and Error Analysis

### 🔹 Correct Detections (True Positives)
Model successfully detects waterfowl with high confidence across varied conditions.

### 🔹 Missed Detections (False Negatives)
Occur in images with small or partially occluded birds.

### 🔹 Incorrect Detections (False Positives)
Occasionally misclassifies water ripples or reflections as birds.

**Command:**
```bash
python scripts/visualize_results.py
```

Results saved to:
```
Waterfowl_Detection/runs/visualizations/
```

---

## 💡 5. Discussion

### 🗣️ Model Performance
- Achieves 93.5% mAP@50 on test data — excellent detection strength.
- High recall (0.901) shows it captures most birds.
- High precision (0.896) indicates very few false alarms.
- mAP@50–95 (0.565) reflects moderate bounding box tightness, typical for small thermal targets.

### ✅ Strengths
- Excellent precision and recall using only thermal imagery.
- Robust under varying temperature and lighting conditions.
- Lightweight model deployable on embedded hardware.

### ⚠️ Limitations
- Misses overlapping birds and small targets in crowded scenes.
- RGB-thermal fusion could further enhance performance.
- NMS operation fallback on CPU (due to MPS limitation on macOS).

---

## 🔁 6. Future Work
- Integrate **RGB + Thermal fusion** for better multi-modal performance.
- Use **YOLOv8x** or **YOLOv9** for higher accuracy.
- Perform **hyperparameter tuning** using Ultralytics’ automated optimizer.
- Export to ONNX or TensorRT for real-time inference.

---

## 🧠 7. Key Learnings
- Importance of data cleaning (empty labels significantly impact performance).
- Augmentation tuning is critical for thermal datasets.
- YOLOv8 provides excellent balance of accuracy and speed for small objects.

---

## 👤 Author
**Shehariyar Firdous Shaikh (10000753)**
**Lavanya Nagaraj (10001071)**  
Master’s in Artificial Intelligence(MAI), THWS.  


---

## 📎 References
- Ultralytics YOLOv8 Documentation: https://docs.ultralytics.com  
- UAV-Derived Thermal Waterfowl Dataset (Source: Research Publication)  
- PyTorch and OpenCV Documentation  

---

> *"Seeing through heat — teaching machines to detect life where light cannot."*
