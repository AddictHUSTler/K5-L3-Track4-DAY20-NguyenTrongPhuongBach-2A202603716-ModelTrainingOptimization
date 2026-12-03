# Lab N20 · Ca đêm của bạn

**Đề bài, cả lab chỉ có một câu:** lấy một model nhỏ, đo nó ban ngày và ban đêm, rồi dùng **ít nhất 3 kỹ thuật
training** để nó khá hơn ban đêm mà không tụt ban ngày, và **chứng minh** điều đó bằng một phép so sánh công bằng.

**Model và dataset là tuỳ chọn: dùng của riêng bạn.** Bài toán (detection, classification, segmentation, pose…),
framework, kỹ thuật, thứ tự thử: **bạn chọn.** "Đêm" chỉ là điều kiện khó mặc định; bài của bạn có thể là mưa, ảnh
nhoè, camera mới, góc nhìn khác. Không có điểm sàn cho mAP. Điểm nằm ở
việc bạn chẩn đoán đúng, thay đổi có lý do, và đo trung thực, kể cả khi kỹ thuật bạn thử **không** giúp gì.

![Năm bước: chạy thử, baseline, chẩn đoán, cải tiến, chứng minh](assets/journey.svg)

> **Hướng dẫn tương tác (copilot):** mở [`guide/index.html`](guide/index.html) trong trình duyệt (tải repo về, bấm
> đúp file). Mỗi trang một việc: mang model và dữ liệu của bạn, chọn dữ liệu, xem "đêm" giả lập, dựng lệnh train, đọc đường cong, vẽ lịch LR,
> lập ngân sách GPU, mô phỏng may rủi giữa các seed, chọn ngưỡng cho ca đêm, tự chấm theo rubric.
>
> [![Trang đầu của hướng dẫn](assets/guide-cover.jpg)](guide/index.html)

## Cần có khi nộp

| # | Cần có | Ý nghĩa |
|---|---|---|
| 1 | **Baseline có số ngày và đêm** | Một model, một bộ dữ liệu, một lệnh chạy lại được. Metric của bài bạn (mAP, accuracy, IoU…) trên val điều kiện thường và val điều kiện khó ("đêm"). |
| 2 | **Chẩn đoán** | Đường cong train/val nói gì (underfit, overfit, lệch miền)? Vì sao ban đêm tụt? Viết thành giả thuyết. |
| 3 | **≥ 3 kỹ thuật, mỗi lần đổi một thứ** | Mỗi kỹ thuật có lý do (giả thuyết nào), lệnh chạy, và kết quả, dù tốt hay xấu. |
| 4 | **So sánh công bằng** | Kỹ thuật tốt nhất so với baseline trên **≥ 2 seed ghép cặp**. Ngưỡng (nếu bài có ngưỡng) chọn trên val đêm. Test chỉ đo **một lần**, cho model đã chốt. |
| 5 | **`REPORT.md` + log** | Theo khung có sẵn: bảng thí nghiệm, số, ảnh lỗi, giới hạn, lệnh chạy lại. Mỗi run một thư mục trong `runs/` có log train và số đo (không nộp file trọng số). |

## Mọi thứ khác là tự do

- **Dữ liệu (tuỳ chọn):** dataset của bạn (từ N18 hay bất kỳ đâu, ghi nguồn và license). Không có thì dùng
  `construction-ppe` (1,000 ảnh công trường, 12 lớp, CC BY 4.0, tự tải). Điều kiện khó thật thì càng tốt; không có
  thì `tools/make_night.py` làm "đêm giả" từ ảnh của bất kỳ dataset nào.
- **Model (tuỳ chọn):** YOLO26, RT-DETR, detector torchvision, classifier timm, model Hugging Face, model bạn tự viết…
  Chọn cỡ nhỏ để train được nhiều lần.
- **Kỹ thuật:** trong menu dưới đây hoặc thứ bạn tự đọc được. Thử 3 thứ thất bại và giải thích đúng vì sao cũng là
  bài tốt.
- **Chạy ở đâu:** Colab T4, Kaggle, laptop có GPU, Mac M-series (MPS), máy lab.

`tools/` là **bộ đồ nghề tuỳ chọn** (viết cho Ultralytics), không phải đáp án: chia dữ liệu không rò rỉ, làm ảnh đêm, train với lịch WSD
hay LP-FT, đánh giá ngày/đêm, so sánh ghép cặp, chọn ngưỡng, vẽ biểu đồ. Bạn có thể bỏ và tự viết.

## Dùng model và dữ liệu của riêng bạn

Không dùng Ultralytics thì `train.py` / `evaluate.py` không áp dụng, nhưng phần còn lại vẫn dùng được:

| Công cụ | Với model / dataset của bạn |
|---|---|
| `prepare_data.py`, `make_night.py` | chạy được trên mọi thư mục `images/` + `labels/` (nhãn YOLO) hoặc chỉ ảnh; classification: tự chia theo thư mục lớp, chỉ dùng `make_night.py` để làm bản "đêm" |
| `compare.py` | chỉ cần mỗi run có `runs/<tên>_s<seed>/eval_val.json` theo dạng tối thiểu bên dưới |
| `verify.py` | chỉ kiểm REPORT, bảng thí nghiệm, và mỗi run trong bảng có thư mục `runs/<tên>/` không rỗng |

`eval_val.json` tối thiểu (tên metric tuỳ bạn, `compare.py --metric night.acc`):

```json
{"day": {"acc": 0.91}, "night": {"acc": 0.74}}
```

Điều kiện khó không phải đêm? Viết rõ trong REPORT mục 1 bạn chọn điều kiện gì, vì sao nó quan trọng với người
dùng, và val/test của điều kiện đó lấy từ đâu.

## Đường đi: năm bước

```bash
pip install -r requirements.txt                       # Python 3.10-3.13; Colab: chạy trong một ô với dấu !

# 0 · chạy thử 1 phút, chỉ để biết máy chạy được
python tools/prepare_data.py --source coco8
python tools/train.py --name smoke data=data/coco8/data.yaml epochs=3 imgsz=320

# 1 · baseline: dữ liệu sạch, "đêm", train, đo ngày + đêm (ví dụ với dataset mặc định; thay bằng của bạn)
python tools/prepare_data.py --source construction-ppe          # hoặc: --source path/to/n18/data.yaml --keep-splits
python tools/make_night.py --data data/construction-ppe/data.yaml --preview
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml

# 2 · chẩn đoán
python tools/plots.py runs/base_s0

# 3 · cải tiến: mỗi lần một thay đổi, cùng seed để ghép cặp (ví dụ lịch WSD)
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=... epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002

# 4 · chứng minh: seed thứ hai cho cả hai bên, so sánh ghép cặp, ngưỡng cho ca đêm, test một lần
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*"
python tools/calibrate.py runs/wsd_s0 --rule recall --target 0.45
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final
python verify.py
```

Bản Colab: [`notebooks/n20_colab.ipynb`](notebooks/n20_colab.ipynb): cùng các lệnh trên, có ô lưu `runs/` vào Google
Drive để phiên bị ngắt thì không mất.

## Menu kỹ thuật

Chọn ≥ 3. Cột "để kiểm giả thuyết" là lý do bạn viết trong REPORT; đừng chọn vì tên nghe hay.

| Nhóm | Kỹ thuật | Lệnh (với `tools/train.py`) | Để kiểm giả thuyết |
|---|---|---|---|
| Dữ liệu | **Trộn ảnh đêm vào train** | `make_night.py --train-mix 0.5`, rồi `data=.../data_mix.yaml` | model chưa từng thấy ảnh tối |
| Dữ liệu | **Augmentation độ sáng / màu** | `hsv_v=0.7 hsv_s=0.9` | biến thiên ánh sáng trong train quá hẹp |
| Dữ liệu | Tắt augmentation sai luật | `fliplr=0` (khi có chữ, biển chỉ hướng) | augmentation đang dạy nhãn sai |
| Điểm xuất phát | **Model lớn hơn / pretrained khác** | `model=yolo26s.pt` | n quá nhỏ (underfit) |
| Điểm xuất phát | **LP-FT**: đóng băng backbone rồi mở | `--lpft 10 --freeze-layers 10` | fine-tune toàn bộ làm hỏng đặc trưng pretrained |
| Lịch học | **Lịch LR: cosine, WSD, constant** | `--schedule wsd --decay 0.2` | lịch linear decay quá sớm hoặc quá muộn |
| Lịch học | **LR thật sự** (`optimizer=auto` bỏ qua `lr0`!) | `optimizer=AdamW lr0=0.002` | LR tự chọn không hợp dữ liệu nhỏ |
| Lịch học | Epoch, warmup, `close_mosaic` | `epochs=60 warmup_epochs=1 close_mosaic=5` | chưa hội tụ / mosaic tắt quá muộn |
| Regularization | Weight decay, dropout, label smoothing | `weight_decay=0.001` | overfit (val loss tăng) |
| Tune | **Tìm LR trong ngân sách** | 4–6 giá trị `lr0`, 1 seed, ít epoch, rồi chạy lại người thắng | LR mặc định không tối ưu |
| Độ phân giải | `imgsz` lớn hơn / nhỏ hơn | `imgsz=800` | vật nhỏ ban đêm bị mất chi tiết |
| Tốc độ | AMP, `batch`, `cache=ram`, `workers` | `batch=32 cache=ram` | để chạy được nhiều thí nghiệm hơn trong cùng giờ GPU |
| Ra robot (tuỳ chọn) | Export ONNX / INT8, đo ms/ảnh | `yolo export model=... format=onnx` | nhanh hơn có làm tụt recall đêm? |

![Bốn lịch LR mà tools/train.py hỗ trợ, cùng warmup 3 epoch](assets/lr-schedules.svg)

## Ba điều quyết định điểm

**1. `coco128` là bẫy.** File `coco128.yaml` dùng **cùng 128 ảnh** cho train và val, và cả 128 ảnh nằm trong COCO
train2017, đúng dữ liệu `yolo26*.pt` đã học. Điểm val trên đó đo trí nhớ, không đo khả năng tổng quát. Dùng coco8
chỉ để chạy thử; đo trên dữ liệu N18 của bạn hoặc `construction-ppe`.

**2. Đêm giả không phải đêm thật.** Nếu bạn train trên ảnh do `make_night.py` sinh ra rồi đo cũng trên ảnh nó sinh
ra, một phần cải thiện chỉ là "học thuộc bộ lọc". Nói rõ điều này trong mục *Hạn chế*. Có ảnh đêm thật, dù 20 ảnh,
đo trên đó.

![Trên: ảnh ngày. Dưới: cùng ảnh qua make_night.py. Nhãn giữ nguyên.](assets/night-preview.jpg)

**3. Một run thắng chưa phải bằng chứng.** Đổi seed là số đổi. So sánh **ghép cặp** (cùng seed cho baseline và kỹ
thuật), báo cáo hiệu từng cặp và khoảng tin cậy. Với 2 seed thì p nhỏ nhất có thể là 0.5: bạn chỉ thấy được *hướng*
và *độ dao động*, chưa "chứng minh" được gì. Viết đúng như vậy là đủ điểm.

## Một ví dụ thật: chạy trên MacBook M4

Baseline và "trộn ảnh đêm 50%" trên `construction-ppe`, `yolo26n`, 12 epoch, `imgsz=416`, AdamW lr 0.002, 2 seed.
Đây là ví dụ để bạn biết đầu ra trông thế nào, **không phải đáp án**: chỉ 12 epoch và đêm là đêm giả.

| Run | Ngày mAP50-95 | Đêm mAP50-95 | Đêm tụt | Phút |
|---|---:|---:|---:|---:|
| base_s0 | 0.378 | 0.256 | −0.122 | 4.9 |
| base_s1 | 0.388 | 0.272 | −0.116 | 5.1 |
| mix_s0 | 0.402 | 0.339 | −0.062 | 7.8 |
| mix_s1 | 0.403 | 0.336 | −0.067 | 6.4 |

`compare.py` (đêm): hiệu +0.083 và +0.065, trung bình **+0.074**; ngày cũng +0.019. Đọc đúng mức: hai seed cùng
hướng, p nhỏ nhất có thể là 0.5, đêm là đêm giả cùng bộ lọc với train. Và một **cái bẫy thật**: `data_mix.yaml` có
900 ảnh train thay vì 600, nên mỗi epoch có nhiều bước hơn 1.5×. Phần ngày tăng có thể chỉ nhờ train lâu hơn.
Muốn tách hai hiệu ứng: thêm một run baseline với `epochs=18` (cùng số bước).

Ngưỡng (`calibrate.py`, F1): chọn trên val ngày là 0.29 → recall đêm 0.35; chọn trên val đêm là 0.16 → recall đêm
0.41. Đường LR trong hình trái: đỉnh 0.00165 chứ không phải `lr0=0.002`, vì lịch linear đã giảm trong lúc warmup.

| Đường cong train (seed 0) | mAP ngày vs đêm, từng run |
|---|---|
| ![](assets/demo-curves.png) | ![](assets/demo-day-night.png) |

| Trong hướng dẫn: kéo ngưỡng trên số thật của demo | Trong hướng dẫn: vì sao cần seed ghép cặp |
|---|---|
| [![](assets/guide-thresh.jpg)](guide/index.html#thresh) | [![](assets/guide-seeds.jpg)](guide/index.html#seeds) |

## Ngân sách thời gian

Một epoch trên 600 ảnh, `yolo26n`: khoảng **0.4 phút ở `imgsz=416` và 0.6–0.9 phút ở 640 trên MacBook M4** (đo 2026-12-03, gồm cả val). Colab T4: đo
lần đầu rồi tự lập kế hoạch; trang *Ngân sách GPU* trong hướng dẫn tính giúp. `model.tune()` mặc định chạy
**300 lần train**; đừng bấm nó trên Colab.

| Mốc (4 giờ chiều) | Gợi ý |
|---|---|
| 0:00 | chạy thử coco8, chọn dữ liệu, tạo "đêm" |
| 0:20 | baseline seed 0, đọc đường cong, viết giả thuyết |
| 0:50 | kỹ thuật 1, 2, 3 (seed 0); trong lúc chờ, viết REPORT mục 1–3 |
| 2:30 | seed 1 cho baseline và kỹ thuật tốt nhất; `compare.py`; chọn ngưỡng trên val đêm |
| 3:20 | test **một lần**; ảnh lỗi; hoàn thiện REPORT; `verify.py` |

## Vài luật nhỏ

- **Không chọn gì trên test.** Epoch, ngưỡng, kỹ thuật, seed: chọn trên val. `evaluate.py --split test` cần thêm
  `--final` và ghi lại mỗi lần chạy vào `runs/TEST_LOG.txt`; chạy nhiều lần thì báo đúng số lần.
- **License.** Ultralytics và AlbumentationsX là AGPL-3.0: dùng cho lab thì được; đưa vào sản phẩm đóng thì phải
  xem license. Ghi license dữ liệu trong REPORT.
- **Không nộp `.pt`, không nộp dataset.** `.gitignore` đã chặn sẵn `data/`, `*.pt`, `runs/**/weights/`.

## Cấu trúc

```
README.md  REPORT.md  RUBRIC.md  verify.py  requirements.txt
guide/index.html          hướng dẫn tương tác (mở bằng trình duyệt)
notebooks/n20_colab.ipynb bản Colab
tools/                    đồ nghề tuỳ chọn (mỗi file có --help)
assets/                   hình cho README
data/  runs/              sinh ra khi chạy (không commit)
```
