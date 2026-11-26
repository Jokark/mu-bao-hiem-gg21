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

## Thông tin

Đồ án môn CS417E – Nhóm 9: Trần Cảnh Thuận (30211127369), Đặng Ngọc Quãng (30212333003), Trần Công Tú (30212341312).

Mô hình `models/yolov8s-worldv2.pt` tự tải về khi chạy lần đầu (thư mục `models/` không đưa lên Git).

![Web test](docs/anh/web_ket_qua.png)
