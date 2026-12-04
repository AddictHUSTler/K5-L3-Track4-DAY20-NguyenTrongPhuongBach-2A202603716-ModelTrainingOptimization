# Nguyễn Trọng Phương Bách (2A202603716) · Lab N20

## 1. Bài toán và dữ liệu

Em dùng model yolo26n (có trọng số pretrained) để phát hiện thiết bị bảo hộ trên bộ dữ liệu construction-ppe của Ultralytics (giấy phép CC BY 4.0). Bộ này có 1,000 ảnh công trường với 12 lớp: helmet, gloves, vest, boots, goggles, Person, forklift và các lớp no_* (người không mang đồ bảo hộ tương ứng).

Metric chính là mAP50-95, metric phụ là recall. Dữ liệu được chia lại bằng `tools/prepare_data.py` thành 600 ảnh train, 200 val và 200 test, không để ảnh trùng giữa các tập.

Người dùng model này là người giám sát an toàn lao động. Với họ, bỏ sót một trường hợp thiếu đồ bảo hộ nghiêm trọng hơn báo nhầm, nên recall quan trọng hơn precision.

## 2. Baseline

Baseline train 30 epoch, imgsz 640, batch 32, cache ram, optimizer AdamW, `lr0=0.002`. Em đặt optimizer và LR bằng tay thay vì để `auto`. Lịch LR là linear có warmup nên LR thực tế lên đỉnh 0.00184 ở epoch 3 rồi giảm dần. Máy chạy là RTX 4060 Laptop, mỗi run mất khoảng 4.0 phút.

Kết quả trên val (seed 0): mAP50-95 0.517, mAP50 0.736, precision 0.853, recall 0.678.

```bash
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=32 cache=ram seed=0 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
```

## 3. Chẩn đoán

![Đường cong train và val của base_s0](runs/base_s0/n20_curves.png)

Train loss và val loss đều còn giảm đến epoch 30 (val box loss còn 1.13). mAP50-95 trên val cũng còn tăng chậm, từ 0.50 ở epoch 20 lên 0.515 ở epoch 30. Val loss không tăng trở lại nên model không overfit, và loss giảm đều nên LR không quá cao. Vậy model chưa hội tụ hết sau 30 epoch.

Về ảnh lỗi, model nhận dạng tốt Person, boots, helmet và forklift, nhưng bỏ sót nhiều ở các lớp vi phạm nhỏ và ít mẫu: no_goggle (mAP50-95 khoảng 0.07), no_helmet (khoảng 0.37) và no_gloves (khoảng 0.36). Các số theo lớp này lấy từ lượt đo val của `wsd_s2`. Những vật này thường nhỏ, bị che hoặc nằm chồng lên vật khác. Hai ảnh dưới là nhãn thật và dự đoán của `base_s0` trên cùng một lô ảnh val.

![Nhãn thật](figures/base_s0_val_labels.jpg)
![Dự đoán của base_s0](figures/base_s0_val_pred.jpg)

Từ đó em đặt ba giả thuyết:

- (a) Lịch LR WSD (giữ LR cao rồi giảm nhanh ở cuối) giúp model hội tụ tốt hơn lịch linear.
- (b) Ánh sáng ở công trường thay đổi nhiều, nên tăng augmentation độ sáng (`hsv_v=0.6`) giúp model tổng quát tốt hơn.
- (c) Fine-tune toàn bộ model trên 600 ảnh có thể làm hỏng đặc trưng pretrained, nên LP-FT (đóng băng backbone trước rồi mới mở) có thể giúp.

## 4. Thí nghiệm

Mỗi run dùng cấu hình baseline và chỉ đổi một yếu tố. Hai metric trên val là mAP50-95 (chính) và recall (phụ).

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50-95 | Recall | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | không đổi | không có | 0.5169 | 0.6783 | 4.0 | Mốc so sánh |
| wsd_s0 | `--schedule wsd --decay 0.2` | (a) lịch LR | 0.5127 | 0.6819 | 4.0 | mAP50-95 thấp hơn baseline 0.004; mAP50, precision và recall cao hơn một chút |
| hsv_s0 | `hsv_v=0.6` | (b) ánh sáng | 0.5123 | 0.6792 | 4.0 | mAP50-95 thấp hơn baseline 0.005, không cải thiện |
| lpft_s0 | `--lpft 10 --freeze-layers 10` | (c) giữ đặc trưng pretrained | 0.4897 | 0.6240 | 3.9 | mAP50-95 thấp hơn 0.027, recall thấp hơn 0.054. Có thể do backbone bị đóng băng nên model có ít thời gian học 12 lớp mới hơn; em chưa kiểm tra lại điều này |
| base_s1 | không đổi (seed 1) | xác nhận | 0.5180 | 0.6893 | 4.0 | Cặp với wsd_s1 |
| wsd_s1 | như wsd_s0, seed 1 | xác nhận | 0.5177 | 0.6755 | 4.0 | Chênh baseline rất nhỏ |
| base_s2 | không đổi (seed 2) | xác nhận | 0.5154 | 0.6777 | 4.0 | Cặp với wsd_s2 |
| wsd_s2 | như wsd_s0, seed 2 | xác nhận | 0.5159 | 0.6834 | 4.0 | Chênh baseline rất nhỏ |

Không kỹ thuật nào vượt baseline trên mAP50-95. Cả ba kỹ thuật cũng không nhắm vào vấn đề đã chẩn đoán là chưa hội tụ; em chưa thử tăng số epoch.

## 5. So sánh công bằng

Em chọn wsd để xác nhận thêm vì nó gần baseline nhất và nhỉnh hơn ở mAP50 và recall trên seed 0 (chọn dựa trên val). Kết quả ghép cặp trên 3 seed (0, 1, 2), val:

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

![mAP50-95 của từng run trên val](runs/val_bars.png)

Baseline: base
Cấu hình chốt: wsd

Cả hai khoảng đều chứa 0, nên chưa đủ bằng chứng để nói wsd khác baseline, theo cả mAP50-95 lẫn recall. Điều đó không có nghĩa hai cấu hình giống nhau. Chênh lệch mAP rất nhỏ (dưới 0.005), còn recall giữa các seed chênh tới 0.014. Với thiết lập này, wsd không cho thấy khác biệt so với baseline.

## 6. Ngưỡng

Ngưỡng được chọn bằng cách tối đa hoá F1 trên val của `wsd_s0` (`tools/calibrate.py`). Kết quả là ngưỡng 0.34, cho precision 0.86 và recall 0.68. Với ngưỡng mặc định 0.25, precision là 0.81 và recall là 0.70.

Vì bỏ sót nghiêm trọng hơn báo nhầm, người giám sát có thể dùng ngưỡng thấp hơn, khoảng 0.25: precision giảm khoảng 5 điểm, recall tăng khoảng 2 điểm. Cũng có thể chọn ngưỡng theo mục tiêu recall bằng `--rule recall --target ...`. Trong bài lab này em giữ 0.34 vì đã chọn quy tắc F1 từ trước.

![Precision, recall và F1 theo ngưỡng trên val](runs/wsd_s0/threshold.png)

## 7. Test (một lần)

Model `wsd_s0` với ngưỡng 0.34 được đo trên test đúng 1 lần (theo `runs/TEST_LOG.txt`): mAP50-95 0.528, mAP50 0.741, precision 0.853, recall 0.679.

mAP50-95 trên test cao hơn val của `wsd_s0` (0.513) khoảng 0.015. Hai tập là hai nhóm 200 ảnh khác nhau, và mức chênh này cùng cỡ với dao động ngẫu nhiên giữa các tập nhỏ, nên không rút ra thêm kết luận nào.

## 8. Hạn chế và bước tiếp

Thí nghiệm chỉ có 3 seed, 30 epoch, 600 ảnh train và một nguồn dữ liệu. Val chỉ có 200 ảnh và đã được dùng để chọn kỹ thuật và ngưỡng. Các lớp no_* ít mẫu nên số đo theo lớp dao động nhiều.

Nếu có thêm 20 giờ GPU, em sẽ train lâu hơn (60 epoch trở lên) vì chẩn đoán cho thấy model chưa hội tụ, sau đó thử yolo26s và tìm LR trong một ngân sách cố định. Nếu có thêm 500 ảnh có nhãn, em sẽ ưu tiên gán nhãn thêm cho no_goggle, no_helmet và no_gloves.

## 9. Cách chạy lại

Môi trường: Python 3.12, torch 2.6.0+cu124, ultralytics 8.4.226, RTX 4060 Laptop. Mỗi run mất khoảng 4 phút.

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
