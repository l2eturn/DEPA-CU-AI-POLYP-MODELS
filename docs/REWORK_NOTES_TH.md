# บันทึกการ rework (ลบไฟล์นี้ก่อน publish)

## สิ่งที่เปลี่ยน
- จัดโครงสร้างใหม่: `huawei_model_art/backend` → `app/`, ไฟล์โมเดลทั้งหมด → `weights/` (ตั้งชื่อตามสิ่งที่เป็นจริง), `customize_service.py` + `config.json` → `deploy/modelarts/`
- ลบไฟล์ซ้ำ: `model/` ทั้งโฟลเดอร์ซ้ำกับของใน `huawei_model_art` และ `unuse_modelt.pt` คือไฟล์เดียวกับ `model/best.pt` (md5 ตรงกัน)
- ลบ `__pycache__` ออกจาก git, ลบ `README.txt`
- `.gitignore` เดิมมี `*.md` ทำให้ README.md ไม่ถูก track เลย ตอนนี้เอาออกแล้ว และเพิ่ม `data/`, `runs/` แทน
- เพิ่ม `training/` 5 สคริปต์ (ของเดิมไม่มีโค้ดเทรนใน repo) และ `requirements.txt` รวมที่ root
- กราฟ/CSV ใน `docs/assets/` ดึงมาจาก `train_results` ที่ Ultralytics เก็บไว้ใน checkpoint (ไม่ได้แต่งขึ้น)

## ⚠️ เจอระหว่างตรวจ
1. **app เดิมโหลดโมเดลผิดตัว**: `huawei_model_art/model/best.pt` เป็น **YOLOv8s detect** (ไม่มี mask) แต่ UI/`render.py` ต้องใช้ mask ⇒ overlay ว่าง, `area_pct` เป็น None ตลอด
   ส่วนโมเดล YOLO11s-seg ถูกตั้งชื่อว่า `unuse_modelt.pt` ตอนนี้ app ใช้ seg เป็นค่า default แล้ว ถ้าตั้งใจใช้ detect จริง ให้ตั้ง env `POLYP_M1_PATH=weights/baseline_yolov8s_det.pt`
2. `config.json` (ModelArts) ช่อง `accuracy` = 0.9368 จริงๆ คือ **box mAP50** ไม่ใช่ accuracy ระวังตอนเขียน resume
3. ตัวเลขทั้งหมดเป็นของ **validation** ยังไม่มีผล test → ควรรัน `training/evaluate.py`
4. classifier checkpoint บอกว่า `epoch 2` (best อยู่ต้นมาก) และไม่ได้เก็บ precision ไว้ ถ้าเลือกด้วย recall อย่างเดียวอาจเป็นโมเดลที่ทาย adenoma เยอะเกิน ควรเทรนใหม่แล้วดู confusion matrix

## ❓ ต้องยืนยันเอง
- ชื่อโปรเจคบอกว่า "stomach" แต่ PolypDB เป็นภาพ **colonoscopy (ลำไส้ใหญ่)** และ adenoma/hyperplastic ก็เป็นการแบ่งแบบ colorectal polyp ตอนนี้ README ใช้คำกลางๆ ว่า "endoscopy" ไว้ก่อน ถ้าใช่ colon ควรเปลี่ยนชื่อ repo ด้วย
- URL Kaggle ที่ใช้จริง, และ label histology (adenoma/hyperplastic) มาจากไฟล์ไหน `prepare_classifier_crops.py` ตอนนี้คาดว่าเป็น CSV คอลัมน์ `image,mask,label`
- ชื่อ yaml เดิมคือ `polyp_combined.yaml` แปลว่าอาจรวมหลาย dataset (เช่น PolypDB + Kvasir-SEG)? ถ้าใช่ ต้องเพิ่มใน README หัวข้อ Data
- สัดส่วน split เดิม (ผมตั้ง 80/10/10 ไว้)
- สคริปต์ใน `training/` เขียนใหม่ตาม hyper-parameter ที่อ่านได้จาก checkpoint แต่ **ยังไม่ได้รันจริง** (เครื่องนี้ไม่มี torch และไม่มี data)
- ใส่ screenshot ของ demo ใน `docs/assets/demo.png`
