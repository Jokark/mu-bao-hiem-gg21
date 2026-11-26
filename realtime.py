"""Chế độ realtime: camera / RTSP / file phát theo đúng tốc độ thật.

    python realtime.py 0                                  # webcam
    python realtime.py rtsp://user:pass@ip:554/stream     # camera IP
    python realtime.py test_videos/v2_full.mp4            # file, phát như camera (bỏ khung nếu không kịp)
    python realtime.py test_videos/v2_full.mp4 --no-show --save outputs/rt.mp4 --json outputs/rt.json

Luồng đọc luôn giữ khung MỚI NHẤT; nếu xử lý chậm hơn nguồn thì khung cũ bị bỏ qua,
nên kết quả luôn theo kịp hình hiện tại (độ trễ thấp) thay vì bị dồn hàng.
"""
import argparse
import json
import threading
import time

import cv2

import helmet_core as hc


class LatestFrameReader:
    """Đọc nguồn ở luồng riêng, chỉ giữ khung mới nhất. File được phát theo FPS gốc để giống camera."""

    def __init__(self, src, realtime_file=True):
        self.cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not self.cap.isOpened():
            raise SystemExit(f"Không mở được nguồn: {src}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.is_file = not str(src).isdigit() and not str(src).lower().startswith(("rtsp", "http"))
        self.pace = self.is_file and realtime_file
        self.lock = threading.Lock()
        self.frame, self.idx, self.read_count, self.done = None, -1, 0, False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        t0 = time.perf_counter()
        while True:
            ok, f = self.cap.read()
            if not ok:
                self.done = True
                return
            if self.pace:  # phát file đúng tốc độ thật
                wait = t0 + self.read_count / self.fps - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            with self.lock:
                self.frame, self.idx = f, self.read_count
            self.read_count += 1

    def latest(self, last_idx):
        while True:
            with self.lock:
                if self.idx != last_idx and self.frame is not None:
                    return self.idx, self.frame
            if self.done:
                return None, None
            time.sleep(0.001)


def main():
    ap = argparse.ArgumentParser(description="Phát hiện mũ bảo hiểm realtime")
    ap.add_argument("source")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--no-confirm", action="store_true")
    ap.add_argument("--recheck", type=int, default=5, help="người đã theo dõi: phóng to kiểm tra lại mỗi N khung")
    ap.add_argument("--head", action="store_true", help="dùng mô hình tự huấn luyện (camera đặt trên cao)")
    ap.add_argument("--no-hood", action="store_true", help="tắt kiểm tra trùm mũ áo")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--save")
    ap.add_argument("--json")
    ap.add_argument("--seconds", type=float, default=0, help="dừng sau N giây (0 = đến hết nguồn / bấm q)")
    a = ap.parse_args()

    st = hc.Settings(imgsz=a.imgsz, confirm_helmet=not a.no_confirm, layout="plain", recheck_every=a.recheck,
                     head_mode="vote" if a.head else "off", hood_check=not a.no_hood)
    rd = LatestFrameReader(a.source)
    _, first = rd.latest(-1)
    if first is None:
        raise SystemExit("Nguồn không có khung hình")
    H, W = first.shape[:2]
    pipe = hc.Pipeline(st, W, H)
    # khởi động (nạp model, CUDA) trước khi tính giờ
    pipe.step(first, 0.0)
    pipe.prof.clear(); pipe.n = 0
    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), rd.fps, (W, H)) if a.save else None

    last, processed, t0, fps_ema = -1, 0, time.perf_counter(), None
    lat = []
    while True:
        idx, frame = rd.latest(last)
        if frame is None:
            break
        tf = time.perf_counter()
        last = idx
        dets, loose = pipe.step(frame, idx / rd.fps)
        out = hc.draw_annotations(frame, dets, loose, pipe.tracks)
        dt = time.perf_counter() - tf
        lat.append(dt)
        fps_ema = 1 / dt if fps_ema is None else 0.9 * fps_ema + 0.1 / dt
        n_ok, n_bad, n_unk = pipe.counts()
        cv2.putText(out, f"{fps_ema:5.1f} FPS  {hc.device_name()}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(out, f"{fps_ema:5.1f} FPS  {hc.device_name()}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        processed += 1
        if writer:
            writer.write(out)
        if not a.no_show:
            cv2.imshow("Mu Bao Hiem - realtime (q de thoat)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if a.seconds and time.perf_counter() - t0 >= a.seconds:
            break
    elapsed = time.perf_counter() - t0
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    lat.sort()
    stats = {
        "thiet_bi": hc.device_name(), "imgsz": a.imgsz, "xac_nhan_cheo": not a.no_confirm, "mo_hinh_tu_train": a.head,
        "fps_nguon": round(rd.fps, 2), "khung_nguon_da_doc": rd.read_count, "khung_da_xu_ly": processed,
        "ti_le_khung_xu_ly": round(processed / max(1, rd.read_count), 3),
        "fps_xu_ly": round(processed / elapsed, 1),
        "ms_khung_trung_vi": round(1000 * lat[len(lat) // 2], 1) if lat else 0,
        "ms_khung_p95": round(1000 * lat[int(len(lat) * 0.95)], 1) if lat else 0,
        "ms_tung_buoc": pipe.ms_per_stage(),
        "co_mu": pipe.counts()[0], "khong_mu": pipe.counts()[1], "chua_ro": pipe.counts()[2], "kiem_tra_mu_ao": st.hood_check,
    }
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    if a.json:
        json.dump(stats, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
