# แผนทวนความรู้: แต่ละส่วนของโปรเจคตรงกับบทไหน

ใช้คู่กับ `~/coding_prac/book/machineLearing` (ชื่อไฟล์ตามโฟลเดอร์ `lecture/` และ `lab/ROADMAP.md`)

| ส่วนในโปรเจค | ไฟล์ | ต้องอธิบายได้ว่า | ทวนจาก |
|---|---|---|---|
| เตรียมข้อมูล, แบ่ง train/val/test | `training/prepare_seg_dataset.py` | ทำไมต้องแบ่งแบบ stratified ตาม modality, ทำไมต้องมี test ที่ไม่แตะเลย | C6_Cleaning_Labels_Validation, C8 (`C8-7_Split_Train_Test`) |
| data leakage | `training/prepare_classifier_crops.py` | ทำไมแบ่งตาม "ภาพ" ก่อนค่อย crop | C6, D3_Model_Evaluation |
| CNN, convolution, pooling | (backbone ของ YOLO และ EfficientNet) | convolution ทำอะไร ทำไมเหมาะกับภาพ | F3_CNN_Fundamentals (`F3-1_CNN_CIFAR10`), B2_Math_Backprop_CNN_Entropy |
| Transfer learning | `training/train_classifier.py` | ทำไมใช้น้ำหนัก ImageNet, ทำไมเปลี่ยนแค่ `classifier[1]` | F4_CNN_Architectures_Transfer (`F4-1_Transfer_EfficientNetV2`) |
| Detection / Segmentation | `training/train_detector.py` | classification vs detection vs segmentation ต่างกันยังไง, IoU, NMS | F5_Vision_Tasks_SOTA (`F5-1_YOLOv8_Object_Detection`) |
| Optimizer, lr, augmentation, early stopping | `train_detector.py` (`SEG_ARGS`) | AdamW, warmup, patience=20 ทำอะไร, augmentation ตัวไหนเหมาะกับภาพส่องกล้อง | F2_NN_Training_Regularization, B1_Math_Gradient_Descent |
| Cross-entropy + class weight | `train_classifier.py` | ทำไมต้องถ่วงน้ำหนักเมื่อคลาสไม่สมดุล | B2 (entropy), D9_Logistic_Regression |
| Metrics | `training/evaluate.py`, README ส่วน Results | precision/recall/F1, mAP50 กับ mAP50-95 ต่างกันยังไง, ทำไมงานแพทย์เน้น recall | D3_Model_Evaluation |
| Deploy | `app/`, `deploy/modelarts/` | โหลดโมเดลครั้งเดียวตอน start, preprocessing ตอน train กับ inference ต้องตรงกัน | G2 (หัวข้อ deploy) / ประสบการณ์ตรง |

## คำถามที่น่าจะโดนถามตอนสัมภาษณ์
1. ทำไมแยกเป็น 2 โมเดล ไม่ทำ detector ตัวเดียว 3 คลาส
2. mAP50 = 0.937 แปลว่าอะไร และทำไมต้องดู mAP50-95 ด้วย
3. ตัวเลขใน README เป็นของ val หรือ test, ถ้าเป็น val ทำไมมันมองโลกแง่ดีเกินจริง
4. ทำไม YOLOv8s มี precision สูงกว่า แต่เลือก YOLO11s-seg
5. เลือก checkpoint ด้วย adenoma recall อย่างเดียวมีปัญหาอะไร (ทายว่า adenoma หมดก็ได้ recall = 1)
6. ถ้าจะใช้กับวิดีโอจริงแบบ real-time ต้องแก้อะไร
