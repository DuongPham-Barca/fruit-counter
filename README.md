# Fruit Counter

**Nhận diện, theo dõi và đếm 10 loại trái cây trong video.** Dự án xây dựng FruitCounterNet từ khởi tạo ngẫu nhiên, theo dõi các quả qua nhiều khung hình và chỉ tăng bộ đếm khi một track đã xác nhận đi qua vạch theo hướng được chọn. Video đầu ra hiển thị bounding box, ID track, vạch đếm và `TOTAL` theo thời gian.

> **Kết quả run 40 epoch:** mAP50 tốt nhất trên tập validation đạt **29,42%** ở epoch 38; validation loss thấp nhất là **0,4617** ở epoch 40. Đây là kết quả validation của một run cụ thể, chưa phải kết quả trên tập test hay benchmark video.

![Biểu đồ train loss, validation loss và mAP50 trong TensorBoard](assets/tensorboard/scalars_epoch40.png)

*Ảnh chụp tab Scalars của TensorBoard sau epoch 40. Đường đậm dùng smoothing 0,6; các số trong bảng kết quả bên dưới lấy từ log gốc.*

## Nội dung

- [Cách hoạt động](#cách-hoạt-động)
- [Cài đặt](#cài-đặt)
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
3. **Line counter** đếm mỗi track một lần khi tâm của nó đi qua vạch dọc theo hướng `ltr` hoặc `rtl`. `TOTAL` trên video là tổng các lần qua vạch, **không phải** số quả đang nhìn thấy trong frame.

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
  --workers 4 --eval-every 2
```

Nếu output này đã có `last.pt`, dùng `--resume auto` để tiếp tục run tương thích, hoặc chọn một `--output` mới để train từ đầu. Checkpoint được lưu như sau:

| File | Cách chọn | Mục đích |
| --- | --- | --- |
| `checkpoints/best_map50.pt` | mAP50 validation cao nhất; **epoch 38** | Ưu tiên để thử nhận diện và đếm video |
| `checkpoints/best_val_loss.pt` | validation loss thấp nhất; **epoch 40** | So sánh theo loss |
| `checkpoints/last.pt` | epoch hoàn tất gần nhất; **epoch 40** | Resume, có cả trạng thái optimizer và AMP scaler |

`best_map50.pt` và `best_val_loss.pt` là checkpoint inference; `last.pt` lớn hơn vì lưu thêm trạng thái để tiếp tục train. Việc resume cũng khôi phục trạng thái random và data loader. Có thể xem tham số gốc trong `run_metadata.json` và từng lần resume trong `resume_metadata_*.json`.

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
| `annotated.mp4` | Video có box, track ID, vạch dọc và bảng `TOTAL` cập nhật theo frame |
| `summary.json` | Tổng cuối cùng, số đếm từng lớp, FPS, cấu hình vạch và danh sách event |
| `events.csv` | Một hàng cho mỗi lần track đi qua vạch, gồm frame, thời gian, ID và lớp |

Điều chỉnh `--line` trong khoảng 0–1 để di chuyển vạch theo chiều ngang; `--direction rtl` dùng cho vật đi từ phải sang trái. Nếu vật chuyển động chủ yếu **về phía camera** hoặc camera di chuyển, bộ đếm qua vạch dọc có thể cho số sai dù model vẫn vẽ box. Các box nhìn thấy cũng không đồng nghĩa tất cả sẽ được đếm: track phải đủ tin cậy, được xác nhận và đi qua vạch đúng hướng.

## Giới hạn hiện tại

- Run tham chiếu chỉ báo cáo **validation mAP50**; chưa có bảng metric trên tập test hay phép đo video có ground truth.
- Model train từ đầu và dữ liệu không cân bằng; lớp mango, peach và một số lớp ít mẫu còn yếu. Không nên diễn giải mAP50 29,42% là độ chính xác đếm trên mọi video.
- Bộ đếm giả định góc quay cố định và chuyển động ngang qua một vạch dọc. Video đông quả, che khuất hoặc camera pan có thể gây mất track hay đếm sai.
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
├── prepare_coco.py             Chọn dữ liệu COCO
├── prepare_open_images.py      Chọn dữ liệu Open Images
└── split_fruit.py              Tạo split 80/10/10
tools/                          CLI tiện ích
tests/                          Unit và integration tests
```

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

Bộ kiểm tra hiện có **42 test**, gồm đọc dữ liệu, tính AP, kiến trúc, tracker, hiển thị `TOTAL`, tạo video và resume train. Xem thêm [tài liệu dự án chi tiết](TAI_LIEU_DU_AN.md) cho thiết kế và hướng dẫn xử lý lỗi.
