# Evaluation and Discussion

The trained YOLOv8-based waterfowl detection model achieved the following performance on the held-out test dataset:

- **Precision:** 0.896  
- **Recall:** 0.901  
- **mAP@50:** 0.935  
- **mAP@50–95:** 0.565  

These metrics indicate that the model performs very well in distinguishing true waterfowl detections from false alarms.  
A precision of **0.896** means that nearly **90% of all predicted detections** correspond to actual waterfowl instances, while a recall of **0.901** suggests the model successfully detects about **90% of all birds present** in the thermal images.  
This balance between precision and recall reflects a well-generalized model with strong discriminative ability, capable of capturing most waterfowl instances while keeping false detections minimal.

The **mAP@50 score of 0.935** further confirms the model’s accuracy at moderate Intersection-over-Union (IoU) thresholds. It shows that at least 93% of the predictions overlap correctly with ground truth bounding boxes. However, the **mAP@50–95 score of 0.565** reveals that performance gradually declines when the IoU threshold is increased, meaning the model’s bounding boxes are occasionally slightly misaligned or not perfectly centered on the targets. This is a common characteristic in thermal object detection due to lower visual contrast and less distinct object boundaries.

---

## How Well the Model Detects Waterfowl
Overall, the detector demonstrates **excellent sensitivity and precision** on thermal imagery.  
It consistently identifies single and clustered birds, even when they appear at small scales or in dense flocking patterns.  
Most **true positives** correspond to birds captured in open water or high-contrast regions, where the thermal signature is clearly distinguishable from the background.  
The **false positives** mainly occur in scenes containing floating debris, water reflections, or high-temperature noise sources (like sun-heated rocks), which mimic bird-shaped heat patterns.  
Despite these challenges, the model maintains strong generalization and stability across the test set.

---

## Strengths of Using Thermal Imagery
1. **Effective under varying illumination** — Thermal imagery enables reliable detection during dawn, dusk, and nighttime, where RGB-based models struggle.  
2. **Background simplicity** — Water surfaces in thermal frames typically appear uniform, making hot objects (birds) stand out clearly.  
3. **Reduced dependency on color or texture** — The thermal signature provides robustness against lighting changes, camouflage, and visual noise.  
4. **Privacy-friendly sensing** — Thermal data does not reveal identifying visual details, making it suitable for wildlife research and monitoring.

---

## Weaknesses and Limitations
1. **Limited spatial detail** — Thermal cameras produce lower-resolution images, which can lead to **bounding box misalignment** (explaining the drop from mAP@50 to mAP@50–95).  
2. **Overlapping detections** — When multiple birds cluster closely, their heat signatures merge, making **individual identification challenging**.  
3. **False positives from reflections or hot objects** — Thermal reflections from water, rocks, or vegetation can sometimes mimic bird signatures.  
4. **Loss of contextual cues** — Without RGB information, distinguishing between species or identifying posture and behavior is difficult.

---

## Conclusion
In summary, the trained thermal-based YOLOv8 model demonstrates **robust and reliable performance** for automated waterfowl detection.  
It achieves **high precision and recall**, effectively balancing sensitivity and selectivity.  
Thermal imagery proves particularly valuable for **low-light or visually complex aquatic environments**, though future improvements could be achieved by **multi-modal fusion** (combining RGB and thermal inputs) or **enhanced data augmentation** to simulate diverse environmental conditions.
