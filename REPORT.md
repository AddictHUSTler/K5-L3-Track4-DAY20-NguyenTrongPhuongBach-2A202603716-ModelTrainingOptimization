# <Tên nhóm / tên bạn> · Ca đêm

> Thay mọi dòng bắt đầu bằng `>` bằng nội dung của bạn (verify.py bỏ qua chúng). Mỗi mục 3–10 câu, có số, có lệnh.

## 1. Bài toán và dữ liệu

> Model + dữ liệu nào (của bạn / construction-ppe / khác, nguồn + license), bài toán và metric, điều kiện khó là gì
> (đêm hay điều kiện khác của bạn, vì sao), bao nhiêu ảnh mỗi split, chia theo gì để không rò rỉ,
> "đêm" là thật hay giả (make_night.py, strength bao nhiêu). Robot / người dùng nào chịu hậu quả khi model sai
> trong điều kiện khó?

## 2. Baseline

> Model, epochs, imgsz, batch, optimizer + LR **thật sự** (xem dòng `optimizer:` trong log), thiết bị, phút/run.
> Metric (mAP50-95, accuracy, IoU…) ở điều kiện thường và điều kiện khó, trên val. Lệnh chạy lại.

## 3. Chẩn đoán

> Đường cong nói gì (dán `n20_curves.png`)? Underfit, overfit, chưa hội tụ, lệch miền? Ví dụ 2–3 ảnh đêm model sai.
> Từ đó: 2–3 giả thuyết vì sao đêm tụt.

## 4. Thí nghiệm

> Bảng: mỗi dòng một run. Mỗi kỹ thuật đổi **một** thứ so với baseline. Ghi cả kỹ thuật thất bại.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Ngày mAP50-95 | Đêm mAP50-95 | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | | | | |
| | | | | | | |

## 5. So sánh công bằng

> Kỹ thuật (hoặc tổ hợp) tốt nhất vs baseline, ≥ 2 seed ghép cặp: dán output `compare.py` (đêm, và ngày để chắc
> ngày không tụt). Khoảng tin cậy có cắt 0 không? Bạn tin kết quả đến đâu?

## 6. Ngưỡng cho ca đêm

> Quy tắc chọn (F1, hay recall ≥ mục tiêu vì sao), ngưỡng chọn trên val ngày vs val đêm, recall đêm ở mỗi ngưỡng
> (dán `threshold.png`). Robot nên dùng ngưỡng nào ban đêm?

## 7. Test (một lần)

> Model đã chốt + ngưỡng đã chốt → số test ngày và đêm. Số lần đã chạy test (`runs/TEST_LOG.txt`). Test khác val
> nhiều không, vì sao?

## 8. Hạn chế và bước tiếp

> Đêm giả vs đêm thật, ít seed, ít ảnh, một nguồn... Nếu có thêm 20 giờ GPU hoặc 200 ảnh đêm thật, bạn làm gì trước?

## 9. Cách chạy lại

> Lệnh đầy đủ từ repo sạch đến bảng ở mục 4, phiên bản (Python, torch, ultralytics), thiết bị.

```bash
pip install -r requirements.txt
```
