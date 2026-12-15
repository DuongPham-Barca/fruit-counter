# Fruit Counter

**Bài thực hành** · [So sánh hai mô hình train từ đầu](#so-sánh-hai-mô-hình) · [Demo ảnh trên Colab](notebooks/demo_colab.ipynb)

**Nhận diện, theo dõi và đếm 10 loại trái cây trong video.** Dự án xây dựng FruitCounterNet từ khởi tạo ngẫu nhiên, theo dõi các quả qua nhiều khung hình và chỉ tăng bộ đếm khi một track đã xác nhận đi qua vạch theo hướng được chọn. Video đầu ra hiển thị khung nhận diện, ID, vạch đếm, số quả được đánh dấu trong hình và số lượt qua vạch.

> **Kết quả run 40 epoch:** mAP50 tốt nhất trên tập validation đạt **29,42%** ở epoch 38; validation loss thấp nhất là **0,4617** ở epoch 40. Đây là kết quả validation của một run cụ thể, chưa phải kết quả trên tập test hay benchmark video.

![Biểu đồ train loss, validation loss và mAP50 trong TensorBoard](assets/tensorboard/scalars_epoch40.png)

*Ảnh chụp tab Scalars của TensorBoard sau epoch 40. Đường đậm dùng smoothing 0,6; các số trong bảng kết quả bên dưới lấy từ log gốc.*

## Nội dung

- [Cách hoạt động](#cách-hoạt-động)
- [Cài đặt](#cài-đặt)
- [Đếm video trên web](#đếm-video-trên-web)
- [Dữ liệu](#dữ-liệu)
- [Huấn luyện và checkpoint](#huấn-luyện-và-checkpoint)
- [Kết quả run 40 epoch](#kết-quả-run-40-epoch)
- [TensorBoard và cách đọc log](#tensorboard-và-cách-đọc-log)
- [Đánh giá và chạy video](#đánh-giá-và-chạy-video)
- [Giới hạn hiện tại](#giới-hạn-hiện-tại)
- [Cấu trúc dự án và kiểm tra](#cấu-trúc-dự-án-và-kiểm-tra)

## Cách hoạt động

```text
Video → giải mã bằng FFmpeg → FruitCounterNet → tracker → đếm qua vạch → video + JSON + CSV
```

1. **FruitCounterNet** dự đoán bounding box, lớp và độ tin cậy cho từng quả. Mô hình có backbone ResNet, FPN, RPN và RoI box head theo thiết kế hai giai đoạn kiểu Faster R-CNN. Các lớp CNN và head được khai báo trong mã nguồn của dự án; run bên dưới **không dùng pretrained weights**.
2. **Tracker** ghép các detection giữa các frame bằng IoU, dự đoán Kalman và cơ chế điểm cao/điểm thấp theo phong cách ByteTrack. Track cần được xác nhận trước khi đếm.
3. **Line counter** đếm mỗi track một lần khi tâm của nó đi qua vạch dọc theo hướng `ltr` hoặc `rtl`, hoặc qua vạch ngang từ dưới lên theo hướng `btt`.

Mười lớp theo thứ tự nhãn YOLO: `orange`, `apple`, `banana`, `pear`, `strawberry`, `pineapple`, `watermelon`, `mango`, `lemon`, `peach`. Label 0 của detector được dành cho `background`.

## Cài đặt

Yêu cầu Python **3.10+**, `ffmpeg`/`ffprobe` và các gói trong `pyproject.toml`. Các lệnh dưới đây chạy từ thư mục gốc repository trên Linux hoặc WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
ffmpeg -version
python -c 'import torch; print("CUDA available:", torch.cuda.is_available())'
```

Run GPU cần bản PyTorch tương thích với driver/CUDA của máy. Có thể dùng `--device cpu` cho lệnh đánh giá hoặc đếm video nếu không có CUDA; tốc độ sẽ thấp hơn. Tập dữ liệu và checkpoint nằm trong `data/datasets/` và `outputs/`, là artifact cục bộ được `.gitignore` bỏ qua. Một clone mới cần chuẩn bị dữ liệu và train hoặc cung cấp checkpoint trước khi chạy inference.

## Đếm video trên web

Ứng dụng chạy cục bộ trên máy có checkpoint. Cần FFmpeg hỗ trợ `libx264` để xuất MP4 phát được trên trình duyệt.
Sau bước cài đặt, chạy từ thư mục gốc dự án.

```bash
.venv/bin/python -m pip install -e '.[web]'
PYTHONPATH=src .venv/bin/python -m fruit_counter.web --port 8018
```

Mở [FruitCounter](http://127.0.0.1:8018) trong trình duyệt trên cùng máy. Mặc định web dùng
`outputs/fruit_counter_net_r50_fruit10_512/checkpoints/best_map50.pt` và chọn CUDA nếu có, nếu không thì dùng CPU.
Có thể thêm `--weights path/to/model.pt` hoặc `--device cpu` vào lệnh khởi động.

1. Chọn **Tải video lên** và chọn tệp MP4, MOV hoặc WebM tối đa 500 MB.
2. Tua tới đoạn thấy rõ quả và chọn kiểu vạch.
   - **Vẽ vạch** cho phép kéo từ điểm đầu đến điểm cuối hoặc chạm lần lượt vào hai điểm để vẽ một đoạn thẳng ở góc bất kỳ. Kéo từng đầu để chỉnh, bấm **Đảo chiều** để đổi hướng mũi tên hoặc **Vẽ lại** để xóa đoạn đang chỉnh. Bộ đếm chỉ ghi nhận khi tâm quả cắt đoạn giữa hai đầu theo chiều mũi tên.
   - **Vạch có sẵn** cho phép chọn hướng và kéo cả vạch ngang hoặc dọc. Thanh vị trí cho phép chỉnh từ 5% đến 95%. Với **Dưới lên trên ↑**, vị trí vạch tính từ mép trên.
3. **Trong hình** là số track đã xác nhận có quan sát ở khung hiện tại. **Qua vạch** cộng dồn các lượt đúng chiều đến thời điểm đang xem.
4. Bấm thời gian dưới **Nhận diện cao nhất** để xem khung có nhiều vùng được đánh dấu nhất. Bấm một lượt trong **Nhật ký qua vạch** để kiểm tra thời điểm đếm. Hai chỉ số đều có thể bị ảnh hưởng bởi nhận diện trùng và bỏ sót.
5. Chọn **Vẽ vạch và đếm lại** dưới video để thay đổi hướng hoặc vị trí cho toàn bộ video. Bấm **Đếm lại với vạch mới** để tạo kết quả riêng và giữ lần đếm trước.
6. Chọn **Xuất kết quả** để tải video có nhãn, bảng CSV hoặc báo cáo JSON.

**Lịch sử** đọc kết quả đã hoàn tất trong `outputs/web/<id>/`. Web xóa bản sao tệp tải lên sau khi xử lý.
Tùy chọn lưu dữ liệu đếm lại được bật mặc định trên giao diện. Web giữ video thu nhỏ không tiếng
(`replay.mp4`) và các dự đoán từng khung (`detections.jsonl.gz`) ở máy cục bộ để tính lại mà không cần chạy mô hình.
Các lần đếm lại dùng chung hai tệp qua liên kết cứng. Khi tắt tùy chọn này hoặc mở kết quả cũ thiếu dữ liệu,
hãy chọn lại video gốc khi đổi vạch.
Video đầu ra có nhãn và không có âm thanh. Với video CLI đã xử lý trước đây, mở đúng file
`annotated.mp4` trong thư mục đầu ra hoặc tải video nguồn lên web để phân tích lại.

## Dữ liệu

Ảnh và nhãn được tổng hợp từ **COCO** và **Open Images**, lưu theo định dạng YOLO (`class_id center_x center_y width height`, tọa độ chuẩn hóa 0–1). Mỗi split có hai thư mục `images/` và `labels/`; ảnh không có file nhãn được coi là ảnh nền.

```text
data/datasets/fruit-10-80-10-10/
├── train/{images,labels}/
├── val/{images,labels}/
└── test/{images,labels}/
```

Run được báo cáo trong README dùng **6.391 ảnh train, 799 ảnh validation và 799 ảnh test**. Số lượng box theo lớp trong `dataset.json` cho thấy dữ liệu không cân bằng:

| Lớp | Train boxes | Validation boxes | Test boxes |
| --- | ---: | ---: | ---: |
| Orange | 8.263 | 1.063 | 993 |
| Apple | 4.796 | 640 | 620 |
| Banana | 4.683 | 597 | 516 |
| Pear | 479 | 68 | 64 |
| Strawberry | 5.541 | 621 | 630 |
| Pineapple | 435 | 42 | 45 |
| Watermelon | 547 | 59 | 75 |
| Mango | 178 | 23 | 35 |
| Lemon | 1.505 | 197 | 134 |
| Peach | 412 | 54 | 26 |

Để tạo lại dữ liệu từ nguồn, dùng:

```bash
PYTHONPATH=src .venv/bin/python -m fruit_counter prepare-fruit --workers 16
PYTHONPATH=src .venv/bin/python -m fruit_counter split-fruit
```

Hai bước này tải dữ liệu và tạo split 80/10/10; cần kết nối mạng và dung lượng lưu trữ phù hợp. Quy tắc chọn ảnh, ánh xạ lớp và chống trùng được mô tả trong [tài liệu dữ liệu](data/README.md).

## So sánh hai mô hình

| Đặc điểm | Baseline · `resnet50` | Mô hình tùy biến · `mobile_fcos` |
| --- | --- | --- |
| Kiến trúc | FruitCounterNet, hai giai đoạn | MobileFruitFCOS, một giai đoạn |
| CNN | ResNet-50, các khối bottleneck | Biến thể MobileNetV2, các khối inverted residual |
| Tháp đặc trưng FPN | 256 kênh | 96 kênh |
| Định vị | RPN đề xuất vùng, RoIAlign và head tinh chỉnh box | Dự đoán trực tiếp khoảng cách từ điểm tới bốn cạnh box và độ gần tâm |
| Tham số train được với 10 lớp | 43.302.278 | 1.509.351 |
| Mã nguồn | [model.py](src/fruit_counter/model.py) | [mobile_fcos.py](src/fruit_counter/mobile_fcos.py) và [model.py](src/fruit_counter/model.py) |

Hai mạng đều khởi tạo ngẫu nhiên. Dự án tự định nghĩa các khối CNN, kết nối FPN và thiết kế các nhánh dự đoán. TorchVision cung cấp FPN, cơ chế ghép nhãn, tính loss, giải mã box và NMS. Riêng FCOS dùng hai nhánh tích chập depthwise và pointwise với các lớp đầu ra của TorchVision. Năm mức có bước lưới 4, 8, 16, 32 và 64 pixel. Lưới mịn nhất dành cho quả nhỏ. Các log `classification`, `bbox_regression`, `bbox_ctrness` lần lượt đo focal loss phân lớp, GIoU loss định vị và BCE dự đoán độ gần tâm. Tổng loss hai kiến trúc khác công thức nên dùng mAP50 trên cùng tập test để so sánh.

### Kết quả validation tại epoch 20

| Mô hình | Train loss | Validation loss | mAP50 validation |
| --- | ---: | ---: | ---: |
| ResNet-50 + Faster R-CNN | 0,5131 | 0,4957 | 21,87% |
| MobileFruitFCOS | 1,3319 | 1,3535 | 19,66% |

ResNet-50 hoàn thành 40 epoch. MobileFruitFCOS dùng lịch learning rate 40 epoch và dừng trong epoch 21. Checkpoint cuối cùng hoàn tất ở epoch 20, cũng là mốc có mAP50 validation cao nhất của MobileFruitFCOS. Validation loss thấp nhất của mô hình này là 1,3380 ở epoch 18. Bảng dùng cùng mốc 20 epoch để đối chiếu mAP50.

### Chạy thí nghiệm

Hai mô hình dùng cùng bộ COCO và Open Images đã chia sẵn gồm 6.391 ảnh train, 799 ảnh validation và 799 ảnh test. Lần chạy này giữ nguyên dữ liệu hiện có. Baseline là ResNet-50 khởi tạo ngẫu nhiên trong `outputs/fruit_counter_net_r50_fruit10_512/`. MobileFruitFCOS ghi kết quả vào `outputs/comparison/mobile_fcos/`.

```bash
DATA=data/datasets/fruit-10-80-10-10
.venv/bin/python train_model.py --model mobile_fcos --data "$DATA" \
  --epochs 40 --eval-every 2 --save-every 0
```

Cả hai dùng seed 42, cạnh ngắn 512 px, cạnh dài tối đa 912 px, SGD với LR cơ sở 0,01, warmup và cosine decay. Validation chạy mỗi 2 epoch. `--save-every 0` tắt các bản lưu đánh số theo epoch. Cấu hình này khác yêu cầu ban đầu của bài tập về số epoch và lịch lưu checkpoint.

ResNet-50 và epoch 1 của MobileFruitFCOS dùng batch 1, tích lũy 8 batch. Từ checkpoint epoch 1, MobileFruitFCOS chuyển sang batch 2 và tích lũy 4 batch. `--group-by-aspect` ghép ảnh có tỷ lệ khung hình gần nhau để giảm vùng đệm, rồi xáo trộn các batch. Tất cả 6.391 ảnh được sử dụng trong 3.196 batch. Mỗi epoch vẫn có 799 lần cập nhật, 8 ảnh mỗi lần và 7 ảnh ở lần cuối. Việc ghép ảnh thay đổi thứ tự dữ liệu và cách FCOS chuẩn hóa loss theo số điểm dương trong batch, nên hai cách train có thể cho gradient khác nhau.

| File trong `checkpoints/` | Công dụng |
| --- | --- |
| `last.pt` | Cập nhật sau mỗi epoch hoàn tất, lưu optimizer, AMP scaler, step và trạng thái random để train tiếp |
| `best_map50.pt` | Trọng số có mAP50 validation cao nhất, dùng cho test và demo |
| `best_val_loss.pt` | Trọng số có validation loss thấp nhất |

Nếu phiên bị ngắt sau khi đã có `last.pt`, tiếp tục đến tổng cộng 40 epoch bằng lệnh sau.

```bash
.venv/bin/python train_model.py --model mobile_fcos --epochs 40 --eval-every 2 --save-every 0 \
  --batch-size 2 --accumulate 4 --group-by-aspect --resume auto
```

Chỉ dùng `--resume` cho chính lần train đang làm và kiểm tra phiên trước đã dừng. Nếu thiếu VRAM, thay `--batch-size 2 --accumulate 4 --group-by-aspect` bằng `--batch-size 1 --accumulate 8`. Khi đổi giữa hai chế độ, giữ nguyên số ảnh trên mỗi lần cập nhật và bỏ `--limit-batches`. Xem cấu hình từng lần nạp lại trong `resume_metadata_*.json`. Theo dõi tốc độ ở `train/images_per_second` trên TensorBoard vì số ảnh trong mỗi batch đã thay đổi.

### Kết quả trên tập test và demo

Sau khi cả hai lần train kết thúc, chạy từ thư mục gốc với cùng biến `DATA` như trên.

```bash
for RUN in outputs/fruit_counter_net_r50_fruit10_512 outputs/comparison/mobile_fcos; do
  PYTHONPATH=src .venv/bin/python evaluate_model.py --data "$DATA" --split test \
    --weights "$RUN/checkpoints/best_map50.pt" > "$RUN/test.json" || break
done
.venv/bin/python - <<'PY'
import json
from pathlib import Path
for name in ("fruit_counter_net_r50_fruit10_512", "comparison/mobile_fcos"):
    result = json.loads((Path("outputs") / name / "test.json").read_text())
    print(name, f"mAP50 {result['map']:.2%}", f"Precision {result['precision']:.2%}",
          f"Recall {result['recall']:.2%}", f"AP50 cam {result['classes']['orange']['ap']:.2%}")
PY
```

Precision và recall là trung bình theo lớp tại ngưỡng điểm 0,5 và IoU 0,5. Để so sánh từng lớp, xem `classes` trong hai file `test.json`. README chưa công bố kết quả trên tập test cho hai mô hình.

Tạo gói mã nguồn cho Colab bằng Bash hoặc Zsh sau khi đã có thư mục `outputs/`.

```bash
.venv/bin/python -m zipfile -c outputs/fruit_source.zip src/fruit_counter/{__init__,labels,model,mobile_fcos}.py
```

Mở [demo_colab.ipynb](notebooks/demo_colab.ipynb) trên Google Colab. Tải `fruit_source.zip` ở bước 1, nạp từng file `best_map50.pt` ở bước 2, rồi chọn ảnh mới ở bước 3. Notebook hiển thị khung, nhãn, độ tin cậy và số khung theo lớp của từng mô hình trên cùng ảnh.

## Huấn luyện và checkpoint

Run tham chiếu được cấu hình như sau (xem `outputs/fruit_counter_net_r50_fruit10_512/run_metadata.json` trên máy đã train):

| Tham số | Giá trị |
| --- | --- |
| Backbone | ResNet-50 + FPN, khởi tạo ngẫu nhiên |
| Epoch | 40 |
| Kích thước ảnh | cạnh ngắn 512 px, cạnh dài tối đa 912 px |
| Batch / tích lũy gradient | 1 / 8; effective batch 8 |
| Optimizer | SGD, momentum 0,9; weight decay 0,0001 |
| Learning rate | 0,01; linear warmup rồi cosine decay |
| Device | CUDA, AMP bật; seed 42; 4 data workers |
| Validation | mỗi 2 epoch, gồm validation loss và detection metrics |
| TensorBoard | ghi train scalar mỗi 20 optimizer step |
| Môi trường của run | Python 3.14.4; PyTorch 2.14.1+cu130; TorchVision 0.29.1+cu130 |

Lệnh tạo một run mới có cùng cấu hình chính:

```bash
.venv/bin/python train_model.py \
  --data data/datasets/fruit-10-80-10-10 \
  --output outputs/fruit_counter_net_r50_fruit10_512 \
  --backbone resnet50 --epochs 40 \
  --batch-size 1 --accumulate 8 --lr 0.01 \
  --workers 4 --eval-every 2 --save-every 0
```

Nếu output này đã có `last.pt`, dùng `--resume auto` để tiếp tục run tương thích, hoặc chọn một `--output` mới để train từ đầu. Checkpoint được lưu như sau:

| File | Cách chọn | Mục đích |
| --- | --- | --- |
| `checkpoints/best_map50.pt` | mAP50 validation cao nhất; **epoch 38** | Ưu tiên để thử nhận diện và đếm video |
| `checkpoints/best_val_loss.pt` | validation loss thấp nhất; **epoch 40** | So sánh theo loss |
| `checkpoints/last.pt` | epoch hoàn tất gần nhất; **epoch 40** | Resume, có cả trạng thái optimizer và AMP scaler |

`best_map50.pt` và `best_val_loss.pt` là checkpoint inference; `last.pt` lớn hơn vì lưu thêm trạng thái để tiếp tục train. Việc resume cũng khôi phục trạng thái random và data loader. Có thể xem tham số gốc trong `run_metadata.json` và từng lần resume trong `resume_metadata_*.json`.

### Train tiếp từ weights của chính run trước (warm restart)

`--resume` giữ nguyên lịch LR cũ nên không dùng được khi muốn đổi `--min-size` hoặc bắt đầu chu kỳ LR mới. Dùng `--init-from` để nạp **chỉ weights** từ checkpoint của chính dự án (không phải pretrained từ ngoài), với optimizer và lịch LR mới, vào một `--output` mới:

```bash
PYTHONPATH=src python -m fruit_counter train \
  --data data/datasets/fruit-10-80-10-10 \
  --output outputs/fruit_counter_net_r50_fruit10_v2 \
  --init-from outputs/fruit_counter_net_r50_fruit10_512/checkpoints/best_map50.pt \
  --epochs 60 --batch-size 1 --accumulate 8 --lr 0.005 --seed 42 \
  --min-size 448 512 576 640 --balance-threshold 0.2 --rotate 10 --eval-every 2
```

- `--balance-threshold 0.2`: repeat-factor sampling, ảnh chứa class hiếm (mango, peach...) được lấy nhiều hơn nhưng độ dài epoch không đổi. `0` là tắt.
- `--rotate 10`: giới hạn góc xoay augmentation (trước là 30°, làm box bị phình và khó đạt IoU 0.5).
- `--min-size 448 512 576 640`: multi-scale; lúc train chọn ngẫu nhiên một cỡ, lúc suy luận dùng cỡ cuối (640). Đỉnh bộ nhớ đo được 2.25 GB trên RTX 3050 4 GB.

## Kết quả run 40 epoch

**Nguồn số liệu:** `outputs/fruit_counter_net_r50_fruit10_512/logs/metrics.jsonl`; toàn bộ bảng dưới đây là **validation**, không phải test. `mAP50` là trung bình AP của 10 lớp tại IoU 0,5. Precision/recall được tính tại confidence ≥ 0,5 và IoU ≥ 0,5.

| Epoch | Train loss | Val loss | Val mAP50 |
| ---: | ---: | ---: | ---: |
| 2 | 0,7608 | 0,6942 | 4,24% |
| 10 | 0,5861 | 0,5657 | 16,45% |
| 20 | 0,5131 | 0,4957 | 21,87% |
| 30 | 0,4711 | 0,4708 | 25,99% |
| **38 — best mAP50** | **0,4501** | **0,4662** | **29,42%** |
| 40 — final | 0,4492 | **0,4617** | 29,41% |

Ở epoch 40, macro precision là **28,19%** và macro recall là **36,03%**. Train loss giảm từ **0,8141** ở epoch 1 xuống **0,4492**; validation loss cũng giảm tới **0,4617**. mAP50 epoch 40 gần như bằng mức tốt nhất ở epoch 38, nên đường validation chưa cho thấy dấu hiệu overfit rõ trong run này. Tuy nhiên chất lượng nhận diện tổng thể còn hạn chế và chưa được xác nhận trên tập test độc lập.

Trong TensorBoard, run kết thúc ở **31.960 optimizer step**: learning rate giảm về **0,0001**, gradient norm lớn nhất ghi nhận khoảng **4,44** (dưới ngưỡng clip 10), và bộ nhớ tensor PyTorch cao nhất khoảng **2,13 GB**. Không có event `train/skipped_batches`, phù hợp với log epoch không có loss NaN/Inf.

AP50 theo lớp tại **checkpoint tốt nhất (epoch 38)**:

| Lớp | AP50 | Lớp | AP50 |
| --- | ---: | --- | ---: |
| Orange | 31,28% | Pineapple | 21,67% |
| Apple | 25,44% | Watermelon | 41,20% |
| Banana | 20,35% | Mango | **1,25%** |
| Pear | 55,49% | Lemon | 43,56% |
| Strawberry | 39,88% | Peach | 14,06% |

**Mango** có 178 box train và chỉ 23 box validation; ở ngưỡng confidence 0,5, model nhận đúng **0/23** box mango trong epoch 38. Kết quả theo lớp ít mẫu có thể dao động mạnh. AP50 dùng toàn bộ điểm confidence để dựng đường precision–recall, vì vậy AP có thể lớn hơn 0 dù precision/recall tại ngưỡng 0,5 bằng 0.

## TensorBoard và cách đọc log

Mở TensorBoard từ thư mục gốc repository:

```bash
.venv/bin/tensorboard \
  --logdir outputs/fruit_counter_net_r50_fruit10_512/logs/tensorboard \
  --port 6006
```

Truy cập <http://localhost:6006>. Các lần resume tạo nhiều event file trong cùng `logdir`; TensorBoard đọc chúng như một run. Trên tab **Scalars**, nên xem `epoch/loss_total` cùng `val/loss_total` và `val/mAP50` để đánh giá xu hướng. Tab **Images** có `val/confusion_matrix` và `val_predictions/<index>`.

| Tag / trường log | Ý nghĩa | Cách đọc |
| --- | --- | --- |
| `train/loss_total` | Loss trung bình của các batch từ lần ghi scalar trước; thường là **20 optimizer step**, xấp xỉ 160 batch với accumulation 8 | Đường chi tiết sẽ dao động; không phải loss của một batch hoặc toàn bộ epoch |
| `epoch/loss_total` | Loss trung bình của **toàn bộ batch hợp lệ trong riêng epoch đó** | So sánh xu hướng train giữa các epoch |
| `val/loss_total` | Loss trung bình trên tập validation; run này ghi mỗi 2 epoch | Nếu train giảm lâu dài mà val tăng liên tục, cần xem xét overfit |
| `*/loss_classifier` | Loss phân loại quả/nền của RoI head | Thành phần của `loss_total` |
| `*/loss_box_reg` | Loss hiệu chỉnh bounding box của RoI head | Thành phần của `loss_total` |
| `*/loss_objectness` | Loss dự đoán vật thể/nền của RPN | Thành phần của `loss_total` |
| `*/loss_rpn_box_reg` | Loss hiệu chỉnh proposal box của RPN | Thành phần của `loss_total` |
| `val/mAP50`, `val/AP50_<class>` | mAP và AP của từng lớp tại IoU 0,5; AP quét qua **mọi confidence score** | Dùng để chọn `best_map50.pt`; không phải COCO mAP@[0.50:0.95] |
| `val/precision_macro`, `val/recall_macro` | Trung bình precision/recall của 10 lớp tại score ≥ 0,5 và IoU ≥ 0,5 | Đọc cùng mAP; chúng phản ánh một ngưỡng score cụ thể |
| `val/precision_<class>`, `val/recall_<class>`, `val/max_recall_<class>` | Chỉ số của từng lớp | `max_recall` quét tất cả score, khác recall tại 0,5 |
| `val/confusion_matrix` | Hàng là nhãn thật, cột là dự đoán; `background` ở hàng/cột đầu | Hàng nền: false positive; cột nền: quả bị bỏ sót |
| `train/lr`, `train/grad_norm` | Learning rate và chuẩn gradient trước khi giới hạn ở 10 | Kiểm tra lịch LR và gradient tăng bất thường |
| `train/images_per_second`, `train/gpu_peak_memory_gb` | Tốc độ trong cửa sổ log và đỉnh bộ nhớ **tensor PyTorch** | Không phải thời gian toàn epoch hoặc tổng VRAM từ `nvidia-smi` |
| `train/skipped_batches` | Chỉ được ghi khi một batch có loss NaN/Inf và bị bỏ qua | Không xuất hiện trong event files của run 40 epoch này |

Trong terminal, `loss` trên thanh `tqdm` là **batch vừa chạy**, còn `avg_loss` là trung bình từ đầu epoch đến thời điểm đó. Dòng `epoch N done: loss ...` là trung bình **cả epoch**. `step` trong TensorBoard/JSONL là số lần cập nhật optimizer, không phải số batch. Trường `epoch` trong `metrics.jsonl` đánh số từ **0**; `epoch: 39` là epoch thứ **40**. Các trường `val` và `val_loss` chỉ có ở epoch được validation. `seconds` là thời gian train một epoch, chưa gồm validation và lưu checkpoint.

Validation chạy sau khi thanh train của epoch kết thúc, nên terminal có thể trông như đứng vài phút ở epoch cuối. Trong run này, epoch 40 hoàn tất train lúc 15:10:51 UTC ngày 13/12/2026; kết quả validation và checkpoint được ghi lúc khoảng 15:13:50 UTC.

### Ảnh validation từ TensorBoard

Hai ảnh dưới đây được xuất trực tiếp từ event file của **epoch 40**. Trong ảnh dự đoán, box trắng là nhãn thật; box màu là dự đoán của model kèm lớp và confidence.

![Ảnh dự đoán validation của TensorBoard tại epoch 40](assets/tensorboard/validation_prediction_epoch40.png)

![Confusion matrix validation của TensorBoard tại epoch 40](assets/tensorboard/confusion_matrix_epoch40.png)

*Confusion matrix có hàng là nhãn thật, cột là nhãn dự đoán. Hàng `background` chứa các detection dư; cột `background` chứa các quả bị bỏ sót.*

## Đánh giá và chạy video

Đánh giá checkpoint tốt nhất trên **tập test ảnh** (lệnh này in JSON; README chưa công bố số liệu test):

```bash
PYTHONPATH=src .venv/bin/python evaluate_model.py \
  --data data/datasets/fruit-10-80-10-10 \
  --weights outputs/fruit_counter_net_r50_fruit10_512/checkpoints/best_map50.pt \
  --split test --device cuda
```

Để xử lý **một video MP4** và xem kết quả đếm:

```bash
PYTHONPATH=src .venv/bin/python tools/count_video.py \
  path/to/video.mp4 \
  outputs/fruit_counter_net_r50_fruit10_512/checkpoints/best_map50.pt \
  --output outputs/video_result \
  --line 0.5 --direction ltr --device cuda

ffplay -autoexit outputs/video_result/annotated.mp4
```

| File đầu ra | Nội dung |
| --- | --- |
| `annotated.mp4` | Video có box, track ID, vạch đếm, số nhận diện trong hình và lượt qua vạch theo thời gian |
| `summary.json` | Lượt qua vạch (`total`), số đếm từng lớp, FPS, cấu hình vạch, sự kiện, số track hiện diện cao nhất (`peak_visible`) và khung đầu tiên đạt mức đó (`peak_frame`, từ 0, có thể là `null`) |
| `events.csv` | Một hàng cho mỗi lần track đi qua vạch, gồm frame, thời gian, ID và lớp |

| Tham số | Hướng di chuyển | Vị trí vạch với `--line 0.4` |
|---|---|---|
| `--direction ltr` | Trái sang phải → | Dọc, cách mép trái 40% chiều rộng |
| `--direction rtl` | Phải sang trái ← | Dọc, cách mép trái 40% chiều rộng |
| `--direction btt` | Dưới lên trên ↑ | Ngang, cách mép trên 40% chiều cao |

Để đếm từ dưới lên qua giữa khung hình, dùng `--line 0.5 --direction btt` trong lệnh trên. Chọn thư mục đầu ra riêng cho mỗi lần chạy để giữ các kết quả cũ.

## Giới hạn hiện tại

- Run tham chiếu chỉ báo cáo **validation mAP50**; chưa có bảng metric trên tập test hay phép đo video có ground truth.
- Model train từ đầu và dữ liệu không cân bằng; lớp mango, peach và một số lớp ít mẫu còn yếu. Không nên diễn giải mAP50 29,42% là độ chính xác đếm trên mọi video.
- Bộ đếm giả định góc quay cố định và chuyển động qua vạch theo hướng đã chọn. Video đông quả, che khuất hoặc camera pan có thể gây mất track hay đếm sai.
- Trước khi theo dõi, pipeline loại khung bao nhiều quả và giảm các dự đoán chồng lấn. Đây là quy tắc ước lượng có thể bỏ sót quả che nhau. Nên đếm tay các lượt đúng hướng trên một đoạn camera cố định để đo sai số. AP50 trên ảnh đánh giá nhận diện, không đo độ chính xác số lượt qua vạch.
- Checkpoint, dữ liệu và video xuất ra không nằm trong Git; cần tạo hoặc cung cấp riêng để chạy các lệnh với đường dẫn `outputs/`.

## Cấu trúc dự án và kiểm tra

```text
train_model.py                  CLI train dễ đọc
evaluate_model.py               Đánh giá checkpoint trên một split
src/fruit_counter/
├── model.py                    ResNet/FPN/RPN/RoI head
├── dataset.py                  Đọc YOLO và augmentation
├── engine.py                   Train, validation, TensorBoard, checkpoint
├── evaluate.py                 Loss, AP50, precision/recall, confusion matrix
├── tracker.py                  Track và sự kiện qua vạch
├── pipeline.py                 Ghi video đã chú thích, summary, events
├── video.py                    Giải mã và mã hóa qua FFmpeg
├── web.py                      API tải video, tiến độ và lịch sử
├── static/                     Giao diện HTML, CSS, JavaScript và SVG
├── prepare_coco.py             Chọn dữ liệu COCO
├── prepare_open_images.py      Chọn dữ liệu Open Images
└── split_fruit.py              Tạo split 80/10/10
tools/                          CLI tiện ích
tests/                          Unit và integration tests
```

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

Bộ kiểm tra gồm đọc dữ liệu, tính AP, kiến trúc, tracker, hiển thị các bộ đếm, tạo video và resume train. Cài thêm
`.[web,dev]` để chạy các bài kiểm tra API trong `tests/test_web.py`. Giao diện dùng JavaScript thuần, không cần build.

```bash
.venv/bin/python -m pip install -e '.[web,dev]'
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_web.py -v
node --check src/fruit_counter/static/app.js
```

Kiểm tra giao diện bằng cách phát một kết quả, bấm dòng nhật ký và đối chiếu số **Qua vạch** tại thời điểm đó với các dòng
trong `events.csv`. Xem thêm [tài liệu dự án chi tiết](TAI_LIEU_DU_AN.md) cho thiết kế và hướng dẫn xử lý lỗi.
