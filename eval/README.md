# Bộ đánh giá có nhãn

- `make_crops.py`: lấy 17 khung từ 6 video test, cắt vùng đầu người (cao ≥ 15% khung) → `items.json`, `sheet_*.jpg`, `frame_*.png`.
- `labels.json`: nhãn tay theo số trên `sheet_*.jpg` — H = có mũ, N = không mũ, X = không rõ / không phải người (bỏ khỏi phép đo).
- `eval_final.py` → `final.json`: so cách cũ và cách mới (xác nhận chéo) trên 61 người rõ nhãn.
- `speed_confirm.py` → `speed_confirm.json`: thời gian mỗi khung (CPU, 30 khung video 2).
- Các thử nghiệm không dùng: `run_eval.py` (CLIP), `eval_models.py` (YOLO-World s/m/l), `eval_prompts.py` (câu mô tả, TTA), `eval_combo.py`, `helmet_feat.py`, `dbg3.py`.

Chạy từ thư mục gốc repo: `python eval/make_crops.py` rồi `python eval/eval_final.py`.
