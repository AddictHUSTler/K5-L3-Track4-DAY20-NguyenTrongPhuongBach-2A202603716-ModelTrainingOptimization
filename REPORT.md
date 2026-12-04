# Nguyễn Trọng Phương Bách (2A202603716) · Lab N20

## 1. Bài toán và dữ liệu

- **Model:** `yolo26n`, khởi tạo từ trọng số pretrained.
- **Dữ liệu:** `construction-ppe` của Ultralytics (license CC BY 4.0), gồm 1,000 ảnh công trường và 12 lớp: helmet, gloves, vest, boots, goggles, Person, forklift và các lớp `no_*` (không đội mũ, không đeo găng, v.v.).
- **Bài toán và metric:** phát hiện vật thể. Metric chính là mAP50-95, metric phụ là recall.
- **Chia dữ liệu:** 600 train, 200 val, 200 test, bằng `tools/prepare_data.py`. Công cụ này chia sao cho không rò rỉ giữa các tập.
- **Người dùng và lỗi đắt hơn:** người giám sát an toàn lao động. Với họ, bỏ sót một vi phạm (thiếu mũ, găng, kính) nguy hiểm hơn báo nhầm, nên recall quan trọng.

## 2. Baseline

- **Cấu hình:** 30 epoch, `imgsz=640`, batch 32, `cache=ram`, optimizer AdamW với `lr0=0.002`.
- **LR thật:** `lr0` được đặt tay, không dùng `optimizer=auto`. Vì lịch linear có warmup, LR đạt đỉnh 0.00184 ở epoch 3 rồi giảm dần.
- **Thiết bị và thời gian:** RTX 4060 Laptop, khoảng 4.0 phút mỗi run.
- **Kết quả trên val (seed 0):** mAP50-95 0.517, mAP50 0.736, precision 0.853, recall 0.678.

```bash
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=32 cache=ram seed=0 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
```

## 3. Chẩn đoán

![Đường cong train/val của base_s0](runs/base_s0/n20_curves.png)

Đường cong. Train loss và val loss đều giảm đến hết epoch 30 (val box loss còn 1.13). mAP50-95 trên val vẫn tăng chậm, từ 0.50 ở epoch 20 lên 0.515 ở epoch 30. Val loss không tăng lại nên không có overfit. LR không quá cao vì loss giảm đều. Kết luận: model chưa hội tụ hết trong 30 epoch.

Ảnh lỗi. Model nhận dạng tốt `Person`, `boots`, `helmet`, `forklift`. Nó bỏ sót các lớp vi phạm nhỏ và ít mẫu: `no_goggle` (mAP50-95 khoảng 0.07), `no_helmet` (khoảng 0.37) và `no_gloves` (khoảng 0.36). Số theo lớp này lấy từ val của `wsd_s2`. Các vật này thường nhỏ, bị che hoặc nằm chồng lên vật khác. Ảnh dưới đây là nhãn thật (trên) và dự đoán của `base_s0` (dưới) trên cùng một lô ảnh val.

![Nhãn thật](figures/base_s0_val_labels.jpg)
![Dự đoán của base_s0](figures/base_s0_val_pred.jpg)

**Giả thuyết cần kiểm:**

- (a) Lịch LR WSD (giữ LR cao rồi giảm nhanh ở cuối) hội tụ tốt hơn lịch linear.
- (b) Ánh sáng ở công trường thay đổi nhiều, nên tăng augmentation độ sáng (`hsv_v=0.6`) giúp model tổng quát hơn.
- (c) Fine-tune toàn bộ với 600 ảnh có thể làm hỏng đặc trưng pretrained, nên LP-FT (đóng băng backbone trước, mở sau) giúp.

## 4. Thí nghiệm

Mọi run dùng cấu hình baseline và đổi đúng một thứ. Hai metric trên val: mAP50-95 (chính) và recall (phụ).

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50-95 | Recall | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | không đổi | không có | 0.5169 | 0.6783 | 4.0 | Mốc so sánh |
| wsd_s0 | `--schedule wsd --decay 0.2` | (a) lịch LR | 0.5127 | 0.6819 | 4.0 | mAP50-95 thấp hơn baseline 0.004; mAP50, precision và recall cao hơn một chút |
| hsv_s0 | `hsv_v=0.6` | (b) ánh sáng | 0.5123 | 0.6792 | 4.0 | Không cải thiện mAP50-95 (thấp hơn 0.005) |
| lpft_s0 | `--lpft 10 --freeze-layers 10` | (c) giữ đặc trưng pretrained | 0.4897 | 0.6240 | 3.9 | mAP50-95 thấp hơn 0.027, recall thấp hơn 0.054. Một khả năng là backbone bị đóng băng nên model có ít thời gian hơn để học 12 lớp mới; chưa được kiểm tra. |
| base_s1 | không đổi (seed 1) | xác nhận | 0.5180 | 0.6893 | 4.0 | Ghép cặp với wsd_s1 |
| wsd_s1 | như wsd_s0, seed 1 | xác nhận | 0.5177 | 0.6755 | 4.0 | Chênh lệch nhỏ so với baseline |
| base_s2 | không đổi (seed 2) | xác nhận | 0.5154 | 0.6777 | 4.0 | Ghép cặp với wsd_s2 |
| wsd_s2 | như wsd_s0, seed 2 | xác nhận | 0.5159 | 0.6834 | 4.0 | Chênh lệch nhỏ so với baseline |

Không kỹ thuật nào vượt baseline trên metric chính. Cả ba kỹ thuật đều không nhắm vào vấn đề đã chẩn đoán (chưa hội tụ). Tăng số epoch chưa được thử.

## 5. So sánh công bằng

Chọn `wsd` để xác nhận vì nó gần baseline nhất và nhỉnh hơn ở mAP50 và recall trên seed 0 (chọn trên val). Kết quả ghép cặp trên 3 seed (0, 1, 2), val:

```text
metric: map50_95 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.5169  B 0.5127  B-A -0.0043
  seed 1:  A 0.5180  B 0.5177  B-A -0.0003
  seed 2:  A 0.5154  B 0.5159  B-A +0.0005
mean B-A -0.0014   [min, max] [-0.0043, +0.0005]   sign-flip p = 0.750
metric: recall (val)
  seed 0:  B-A +0.0036
  seed 1:  B-A -0.0138
  seed 2:  B-A +0.0058
mean B-A -0.0015   [min, max] [-0.0138, +0.0058]   sign-flip p = 1.000
```

![mAP50-95 từng run trên val](runs/val_bars.png)

Baseline: base
Cấu hình chốt: wsd

Cả hai khoảng đều cắt 0, nên chưa đủ bằng chứng là WSD khác baseline, theo cả mAP50-95 lẫn recall. Điều này không có nghĩa hai cấu hình bằng nhau. Chênh lệch mAP nhỏ (dưới 0.005), còn chênh lệch recall giữa các seed lên tới 0.014. Ở thiết lập này, WSD không cho thấy khác biệt so với baseline.

## 6. Ngưỡng

- **Quy tắc:** chọn ngưỡng tối đa hoá F1 trên val của `wsd_s0` (`tools/calibrate.py`).
- **Ngưỡng chọn:** 0.34, cho precision 0.86 và recall 0.68.
- **So với mặc định 0.25:** precision 0.81 và recall 0.70.
- **Đề xuất cho người dùng:** vì bỏ sót đắt hơn báo nhầm, người giám sát có thể hạ ngưỡng về khoảng 0.25 để đổi khoảng 5 điểm precision lấy 2 điểm recall, hoặc dùng quy tắc `--rule recall --target ...`. Trong bài lab này giữ 0.34 theo quy tắc F1 đã khai báo từ đầu.

![Precision, recall, F1 theo ngưỡng trên val](runs/wsd_s0/threshold.png)

## 7. Test (một lần)

- **Model và ngưỡng:** `wsd_s0`, ngưỡng 0.34.
- **Kết quả trên test:** mAP50-95 0.528, mAP50 0.741, precision 0.853, recall 0.679.
- **Số lượt đo test theo `runs/TEST_LOG.txt`:** 1 lần.
- **So với val:** mAP50-95 trên test cao hơn val của `wsd_s0` (0.513) khoảng 0.015. Hai tập đều chỉ có 200 ảnh khác nhau, mức chênh này cùng cỡ dao động ngẫu nhiên nên không rút ra kết luận nào thêm.

## 8. Hạn chế và bước tiếp

- **Hạn chế:** chỉ 3 seed, 30 epoch, 600 ảnh train, một nguồn dữ liệu. Val chỉ có 200 ảnh và đã được dùng để chọn kỹ thuật và ngưỡng. Các lớp `no_*` hiếm nên số theo lớp rất nhiễu.
- **Nếu có thêm 20 giờ GPU:** thử tăng lên 60 epoch trở lên (theo chẩn đoán chưa hội tụ), thử model `yolo26s`, rồi tìm LR trong một ngân sách cố định.
- **Nếu có thêm 500 ảnh có nhãn:** ưu tiên các lớp `no_goggle`, `no_helmet`, `no_gloves`.

## 9. Cách chạy lại

Python 3.12, torch 2.6.0+cu124, ultralytics 8.4.226, GPU RTX 4060 Laptop. Mỗi run khoảng 4 phút.

```bash
pip install -r requirements.txt
python tools/prepare_data.py --source construction-ppe
C="data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=32 cache=ram optimizer=AdamW lr0=0.002"
D=data/construction-ppe/data.yaml
for s in 0 1 2; do
  python tools/train.py --name base_s$s $C seed=$s
  python tools/evaluate.py runs/base_s$s --data $D
  python tools/train.py --name wsd_s$s --schedule wsd --decay 0.2 $C seed=$s
  python tools/evaluate.py runs/wsd_s$s --data $D
done
python tools/train.py --name hsv_s0 $C seed=0 hsv_v=0.6;  python tools/evaluate.py runs/hsv_s0 --data $D
python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 $C seed=0;  python tools/evaluate.py runs/lpft_s0 --data $D
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall
python tools/plots.py runs/base_s0 runs/base_s1 runs/base_s2 runs/wsd_s0 runs/wsd_s1 runs/wsd_s2 --bars --out runs/val_bars.png
python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data $D --split test --final --reuse
```
