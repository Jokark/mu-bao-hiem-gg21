# Mũ Bảo Hiểm – phát hiện người có / không đội mũ bảo hiểm

Tool làm lại theo video mẫu `snaptik.vn_7565852736965725451.mp4`:
khung xanh **"Mũ bảo hiểm #id"**, khung đỏ **"Không bảo hiểm #id"**, xuất bản 9:16
(tiêu đề neon + video đã vẽ khung ở trên + video gốc ở dưới + bộ đếm).

## Cấu trúc

| File / thư mục | Nội dung |
|---|---|
| `helmet_core.py` | Lõi: phát hiện, theo dõi ID, ghép mũ–đầu, vẽ nhãn tiếng Việt, dựng khung 9:16 |
| `helmet_detect.py` | Chạy bằng dòng lệnh (ảnh hoặc video) |
| `server.py` + `web/index.html` | Web test (Flask) |
| `models/helmet-world.pt` | YOLO-World v2 đã cố định 3 lớp: person / motorcycle helmet / motorcycle |
| `test_videos/` | Video test cắt từ video mẫu (xem dưới) |
| `outputs/` | Kết quả |

## Video test (cắt từ video mẫu)

Video mẫu 576×1024 gồm: tiêu đề (y 0–260), khung đã vẽ (y 261–584), **video gốc (y 595–919)**, logo cuối (từ 22,23s).
Đã cắt phần video gốc (576×324, không có khung vẽ) ra để test:

| File | Thời lượng | Nội dung |
|---|---|---|
| `raw_full.mp4` | 22,2s | Toàn bộ video gốc (có tiếng) |
| `scene1_pho_dong.mp4` | 7,4s | Phố đông, nhiều xe |
| `scene2_truong_hoc.mp4` | 6,8s | Học sinh tan trường |
| `scene3_cap_doi.mp4` | 7,8s | Hai người trên xe, cận cảnh |
| `v2_full.mp4` | 39,6s | Video 2 (tin giao thông, học sinh không đội mũ, nhìn từ phía sau) – vùng 16:9 720×404 cắt từ khung dọc 720×1280 (y 439–842), bỏ outro |
| `v2_canh1_doan_xe.mp4` | 8s | Video 2, giây 2–10: đoàn xe học sinh |
| `v2_canh2_xe_tai.mp4` | 8s | Video 2, giây 14–22: chen giữa ô tô, xe tải |
| `v2_canh3_duong_rong.mp4` | 8s | Video 2, giây 31–39: đường rộng, nhiều xe |
| `mau_da_ve_khung.mp4` | 22,2s | Phần đã vẽ khung của video mẫu – để **đối chiếu** kết quả |

## Chạy

```powershell
pip install -r requirements.txt
python server.py          # rồi mở http://127.0.0.1:8765  (hoặc bấm run_web.bat)
```

Dòng lệnh:

```powershell
python helmet_detect.py test_videos/scene3_cap_doi.mp4 -o outputs/kq.mp4
python helmet_detect.py anh.jpg                      # ảnh
python helmet_detect.py video.mp4 --layout plain --imgsz 1280 --riders-only
```

## Cách hoạt động

1. **YOLO-World** (open-vocabulary) tìm `person`, `motorcycle helmet`, `motorcycle` (imgsz 960).
2. **ByteTrack** gán ID cho từng người.
3. **Ghép mũ ↔ người toàn cục**: mũ phải nằm ở vùng đầu (phần trên khung người, đúng cỡ);
   cặp nào mũ gần tâm đầu nhất được ghép trước → người đứng trước không "cướp" mũ của người phía sau.
4. Người chưa thấy mũ và còn nhỏ → **cắt vùng đầu, phóng to, tìm mũ lần nữa**.
5. Người quá nhỏ (thấp hơn 16% chiều cao khung) mà vẫn chưa thấy mũ → **chưa xác định**, không vẽ / không đếm
   (tránh báo sai "không nón" khi đầu chỉ vài pixel).
6. Nhãn hiển thị theo ~10 khung gần nhất; thống kê cuối theo toàn bộ thời gian xuất hiện của ID.

## Giới hạn

- Video test chỉ 576×324 nên người ở xa rất nhỏ; video gốc độ phân giải cao sẽ chính xác hơn.
- Số "tổng người" có thể cao hơn thực tế khi ID bị nhảy (bị che khuất, đi ra/vào khung).
- Chạy CPU ~0,3 giây/khung. Máy có GPU NVIDIA: cài PyTorch bản CUDA để nhanh hơn nhiều
  (`pip install torch --index-url https://download.pytorch.org/whl/cu121`).

## Đánh giá trên bộ nhãn tay (thư mục `eval/`)

17 khung hình từ 6 video test, cắt vùng đầu của mọi người cao ≥ 15% khung (77 người), gán nhãn bằng mắt
có mũ (H) / không mũ (N) / không rõ (X) – xem `eval/labels.json` và ảnh `eval/sheet_*.jpg`.
Đánh giá trên 61 người rõ nhãn (37 có mũ, 24 không mũ); lớp "dương" là **không mũ** (vi phạm).

| Cách làm | Đúng | Recall "không mũ" | Precision "không mũ" | F1 | ms/khung (CPU) |
|---|---|---|---|---|---|
| Cũ: chỉ "motorcycle helmet" | 58/61 | 0.875 | 1.000 | 0.933 | 170.6 |
| Mới: + xác nhận chéo "safety/crash helmet" | 58/61 | 0.958 | 0.920 | 0.939 | 285.7 |

Đã thử nhưng **không** tốt hơn nên không dùng: CLIP phân loại vùng đầu (82%), YOLO-World cỡ m/l (70–90%, chậm 2–6 lần),
TTA, các câu mô tả khác ("crash helmet", "safety helmet" đứng một mình), thêm lớp đối nghịch "black hair".

Lỗi chính của cách cũ: nhìn từ phía sau, tóc đen ngắn bị nhận là mũ đen. Cách mới bắt buộc ứng viên mũ
có độ tin cậy < 0,45 phải được mô hình xác nhận (lớp "safety helmet"/"crash helmet", chạy lượt riêng) ở cùng vị trí.
Tắt bằng `--no-confirm` hoặc bỏ chọn "Xác nhận chéo mũ" trên web nếu cần nhanh.

## Tốc độ và chế độ realtime

Đo đầu-cuối (phát hiện + vẽ + ghi video 9:16) trên `v2_canh1_doan_xe` (160 khung), script `eval/eval_speed.py`:

| Cấu hình | ms/khung | khung/giây |
|---|---|---|
| CPU – code cũ | 279.4 | 3.6 |
| CPU – code mới | 250.3 | 4.0 |
| CPU – code mới, kiểm tra lại mỗi 5 khung | 183.1 | 5.5 |
| GPU RTX 3050 – code cũ (FP32) | 83.0 | 12.0 |
| GPU – code mới (FP16) | 57.9 | 17.3 |
| GPU – code mới, kiểm tra lại mỗi 5 khung | 35.6 | 28.1 |
| GPU – code mới, imgsz 640 | 41.0 | 24.4 |

Tối ưu đã làm: chạy GPU + FP16; vẽ nhãn bằng OpenCV với ảnh chữ dựng sẵn; ghép khung 9:16 và ghi file ở luồng riêng;
tuỳ chọn `recheck_every` (người đã theo dõi ≥ 8 khung chỉ phóng to kiểm tra lại mỗi N khung).
Đã thử xác nhận chéo trên ô nhỏ thay cho cả khung: nhanh hơn nhưng F1 giảm (0.939 → 0.906), nên mặc định vẫn chạy trên cả khung.

**Realtime** – `python realtime.py <0 | rtsp://... | file.mp4>`: luồng đọc chỉ giữ khung mới nhất, khung cũ bị bỏ khi xử lý không kịp.

| Nguồn (phát như camera) | khung/giây xử lý | tỉ lệ khung được xử lý | độ trễ trung vị |
|---|---|---|---|
| Video 2, 20 khung/giây, kiểm tra lại mỗi 5 khung | 17.7 | 0.778 | 54.9 ms |
| Video 2, imgsz 640 | 19.1 | 0.79 | 31.3 ms |
| Camera Đà Nẵng 1080p, 30 khung/giây | 14.0 | 0.445 | 69.7 ms |
| Camera Đà Nẵng + mô hình tự huấn luyện | 12.2 | 0.387 | 80.8 ms |

## Huấn luyện từ camera trực tiếp (thư mục `train/`)

Nguồn: luồng YouTube trực tiếp “Camera PTZ … Đà Nẵng” (`G_G8A6JU_LI`). Luồng cho tua lại 4 giờ, nên lấy được cảnh ban ngày.

1. `fetch_dvr.py`: mỗi 90 giây tải 1 đoạn 5 giây (1080p) trong khoảng 13:45–17:00 → 258 khung.
2. `pseudo_label.py`: pipeline hiện tại gán nhãn sơ bộ “đầu có mũ / đầu không mũ”, chỉ giữ ca chắc chắn, tô xám người chưa chắc.
3. Rà tay (`review_sheets.py`, `corrections.json`): toàn bộ 265 nhãn “không mũ” (chỉ 66% đúng sẵn) + mẫu 120 nhãn “có mũ” (93% đúng)
   → đổi lớp 38 nhãn, bỏ 61 nhãn. Còn 1448 đầu có mũ, 177 đầu không mũ.
4. `train.py`: YOLOv8s (COCO) 60 epoch, 960 px, RTX 3050 → `models/head-helmet.pt` (val mAP50 0,862).

Đánh giá (`eval/eval_head.py`, `eval_cam/eval_head_cam.py`); mô hình tự huấn luyện chỉ đè kết luận khi độ tin cậy ≥ 0,7:

| Bộ test | Trước khi train | Sau khi train (vote 0,7) |
|---|---|---|
| Camera Đà Nẵng, 121 người, thời điểm không dùng để train | đúng 108/121, F1 0.735 | đúng 115/121, F1 0.857 |
| Video 1 + 2, 61 người (kiểu camera khác) | đúng 58/61, F1 0.939 | đúng 57/61, F1 0.913 |

→ Bật mô hình tự huấn luyện cho camera đặt trên cao (`--head` / ô “Dùng mô hình tự huấn luyện” trên web); để tắt với video quay ngang từ phía sau.
Ngưỡng 0,7 được chọn sau khi xem bộ test camera nên con số có phần lạc quan (ngưỡng 0,5: F1 0.811).

## Người trùm mũ áo / áo mưa – trạng thái “chưa rõ”

Áo chống nắng hoặc áo mưa trùm lên mũ bảo hiểm: nếu bên trong có đội mũ thì vẫn là đội mũ, nhưng camera không thấy vỏ mũ.
Theo cách gán nhãn phổ biến (lớp `head_unknown`), tool **không** kết luận “không mũ” mà xếp **“Trùm mũ áo – chưa rõ”** (khung vàng, không tính vi phạm).
Chỉ báo “không mũ” khi thấy tóc / đầu trần.

Cách làm: người chưa thấy mũ → cắt vùng đầu, CLIP ViT-B/32 so 2 nhóm câu “mũ áo trùm đầu” / “đầu trần có tóc”; điểm ≥ 0,8 → chưa rõ.
Kết luận cuối theo cả quãng xuất hiện (≥ 50% số khung không thấy mũ là trùm mũ áo → chưa rõ). Tắt bằng `--no-hood` hoặc bỏ chọn trên web.
Đã thử YOLO-World với câu “hood”: không dùng được (bắt 4/22 ca).

Đo (`eval/hood_eval.py`, `eval/eval_hood_final.py`; nhãn T = trùm mũ áo, 22 ca; ngưỡng 0,8 chọn trên chính bộ mẫu này nên có phần lạc quan):

| Bộ test | Cấu hình | Bắt đúng không mũ | Báo nhầm vi phạm: có mũ | Báo nhầm vi phạm: trùm mũ áo | F1 |
|---|---|---|---|---|---|
| Camera Đà Nẵng | không tách | 18/18 | 13 | 6/8 | 0.655 |
| | tách trùm mũ áo | 18/18 | 1 | 2/8 | 0.923 |
| | tự train + tách | 18/18 | 0 | 1/8 | 0.973 |
| Video 1 + 2 | không tách | 23/24 | 2 | 2/2 | 0.902 |
| | tách trùm mũ áo | 22/24 | 1 | 0/2 | 0.936 |

Chi phí: GPU 53.4 ms/khung (đầu-cuối). Hạn chế: 1 người không mũ tóc dày, xù bị xếp “chưa rõ”.

Repo / tài liệu tham khảo cho vấn đề này: hướng dẫn gán nhãn có lớp `head_unknown` (DataVLab), Helm-Detector-DL (ghi nhận nhầm “cap or hood”),
Nqhia/helmet-detection (bỏ phiếu theo cả quãng theo dõi), bộ dữ liệu MHDD (camera giao thông Việt Nam, CC BY 4.0), EMHDD (có cảnh mưa).
