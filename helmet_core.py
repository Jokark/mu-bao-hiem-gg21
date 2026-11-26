"""
Lõi phát hiện "có đội nón bảo hiểm hay không" trên ảnh / video.

Cách làm:
  1. YOLO-World (open-vocabulary) phát hiện 3 lớp: person, motorcycle helmet, motorcycle.
  2. ByteTrack gán ID cho từng người qua các khung hình.
  3. Mỗi người: tìm nón nằm ở vùng đầu (phần trên của khung người).
  4. Làm mượt nhãn theo thời gian (EMA) để nhãn không nhấp nháy.
  5. Vẽ khung xanh "Nón bảo hiểm #id" / đỏ "Không bảo hiểm #id".
  6. Xuất video thường hoặc dạng 9:16 (tiêu đề + video đã vẽ + video gốc) như video mẫu.
"""
from __future__ import annotations

import math
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "helmet-world-v2.pt")
BASE_MODEL_PATH = os.path.join(ROOT, "models", "yolov8s-worldv2.pt")
# "safety helmet" / "crash helmet" dùng để XÁC NHẬN chéo ứng viên "motorcycle helmet":
# nhìn từ phía sau, tóc đen ngắn hay bị nhận là "motorcycle helmet" nhưng hầu như không bị nhận là 2 lớp kia.
# (phải chạy lượt riêng: chung một mô hình thì mỗi ô chỉ giữ lớp điểm cao nhất nên 2 lớp kia bị che mất)
CLASSES = ["person", "motorcycle helmet", "motorcycle"]
C_PERSON, C_HELMET, C_MOTO = 0, 1, 2
CONFIRM_PATH = os.path.join(ROOT, "models", "helmet-confirm.pt")
CONFIRM_CLASSES = ["safety helmet", "crash helmet"]
# mô hình nhóm tự huấn luyện (train/train.py): lớp 0 = đầu có mũ, 1 = đầu không mũ
HEAD_PATH = os.path.join(ROOT, "models", "head-helmet.pt")

GREEN = (40, 220, 90)
YELLOW = (235, 180, 20)
RED = (235, 50, 50)
NEON = (60, 255, 120)


# --------------------------------------------------------------------------- fonts
def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    cands = ["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for name in cands:
        for d in (r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu", "/Library/Fonts"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


# --------------------------------------------------------------------------- settings
@dataclass
class Settings:
    conf_person: float = 0.25      # ngưỡng tin cậy người
    conf_helmet: float = 0.20      # ngưỡng tin cậy ứng viên mũ ("motorcycle helmet")
    confirm_helmet: bool = True    # bắt buộc xác nhận chéo bằng "safety/crash helmet" (chống nhận tóc thành mũ)
    helmet_sure: float = 0.45      # ứng viên mũ có độ tin cậy >= ngưỡng này thì không cần xác nhận
    confirm_mode: str = "frame"    # "frame": chạy lại cả khung (chính xác hơn, mặc định) | "crop": chỉ ô nhỏ quanh ứng viên (nhanh hơn, F1 thấp hơn)
    head_mode: str = "off"         # dùng mô hình tự huấn luyện: "off" | "vote" (chỉ đè khi rất chắc) | "override"
    head_sure: float = 0.7         # ngưỡng tin cậy để mô hình tự huấn luyện được đè kết luận ("vote")
    hood_check: bool = True        # người chưa thấy mũ: CLIP xem là mũ áo trùm đầu hay tóc -> "chưa rõ" (không tính vi phạm)
    hood_thr: float = 0.8          # điểm CLIP "mũ áo" tối thiểu
    recheck_every: int = 1         # người đã theo dõi ≥ 8 khung: chỉ phóng to kiểm tra lại mỗi N khung (1 = mỗi khung)
    confirm_imgsz: int = 224       # cỡ ảnh cho lượt xác nhận trên ô nhỏ
    confirm_pad: float = 3.0       # ô xác nhận = 3 lần cỡ ứng viên mũ
    imgsz: int = 960               # kích thước suy luận (to hơn = bắt vật nhỏ tốt hơn, chậm hơn)
    min_person_h: int = 32         # bỏ qua người quá nhỏ (pixel, theo khung gốc)
    riders_only: bool = False      # chỉ xét người đang ngồi trên xe máy
    judge_ratio: float = 0.16      # kết luận "không nón" chỉ khi người cao >= 16% khung hình (nhỏ hơn = chưa xác định)
    zoom_check: bool = True        # phóng to vùng đầu kiểm tra lại người chưa thấy nón
    min_frames: int = 5            # số khung tối thiểu để tính 1 người vào thống kê
    layout: str = "tiktok"         # "tiktok" (9:16 giống video mẫu) | "plain" (chỉ video đã vẽ)
    title: str = "ỨNG DỤNG PHÁT HIỆN\nCÓ ĐỘI MŨ BẢO HIỂM ?"
    subtitle: str = "Mũ Bảo Hiểm AI"
    stride: int = 1                # suy luận mỗi N khung (N>1 nhanh hơn)
    max_seconds: float = 0         # 0 = xử lý hết video
    keep_audio: bool = True


@dataclass
class Track:
    tid: int
    frames: int = 0
    helmet_frames: int = 0
    first_t: float = 0.0
    last_t: float = 0.0
    recent: list = field(default_factory=list)  # 10 quan sát gần nhất (1 = thấy nón)
    hood_frames: int = 0
    recent_hood: list = field(default_factory=list)

    def add(self, helmet: bool, t: float, hood: bool = False):
        self.frames += 1
        self.helmet_frames += int(helmet)
        self.hood_frames += int(hood and not helmet)
        self.last_t = t
        self.recent.append(int(helmet))
        self.recent_hood.append(int(hood and not helmet))
        del self.recent[:-10]
        del self.recent_hood[:-10]

    @property
    def has_helmet(self) -> bool:
        """Nhãn hiển thị: theo ~10 khung gần nhất (nón hay bị lỡ vài khung nên ngưỡng 40%)."""
        return sum(self.recent) / max(1, len(self.recent)) >= 0.4

    @property
    def final_helmet(self) -> bool:
        """Kết luận cho thống kê: theo toàn bộ thời gian xuất hiện."""
        return (self.helmet_frames + 0.5) / (self.frames + 1) >= 0.35

    @property
    def state(self) -> str:
        """Trạng thái hiển thị: 'mu' | 'chua_ro' (trùm mũ áo) | 'khong'."""
        if self.has_helmet:
            return "mu"
        no = len(self.recent) - sum(self.recent)
        return "chua_ro" if no and sum(self.recent_hood) / no >= 0.5 else "khong"

    @property
    def final_state(self) -> str:
        """Kết luận thống kê: chỉ tính 'không mũ' khi phần lớn khung không mũ là thấy tóc / đầu trần."""
        if self.final_helmet:
            return "mu"
        no = self.frames - self.helmet_frames
        return "chua_ro" if no and self.hood_frames / no >= 0.5 else "khong"


@dataclass
class Det:
    box: tuple  # x1,y1,x2,y2 (toạ độ ảnh gốc)
    head: tuple
    tid: int | None
    helmet: bool
    conf: float
    hood: bool = False   # chưa thấy mũ và vùng đầu giống mũ áo trùm đầu


# --------------------------------------------------------------------------- device
_DEV = None


def _pkw():
    """Tham số thiết bị cho predict/track: GPU + FP16 nếu có CUDA, ngược lại CPU."""
    global _DEV
    if _DEV is None:
        try:
            import torch
            ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
            _DEV = {"device": 0, "half": True} if ok else {"device": "cpu", "half": False}
        except Exception:  # noqa: BLE001
            _DEV = {"device": "cpu", "half": False}
    return _DEV


def device_name():
    if _pkw()["device"] == "cpu":
        return "CPU"
    import torch
    return torch.cuda.get_device_name(0) + " (FP16)"


# --------------------------------------------------------------------------- model
_model = None
_model_lock = threading.RLock()


def _new_model(path=MODEL_PATH, classes=CLASSES):
    from ultralytics import YOLOWorld
    if not os.path.exists(path):  # lần đầu: tạo model cố định class (cần CLIP)
        m = YOLOWorld(BASE_MODEL_PATH)
        m.set_classes(classes)
        m.save(path)
    return YOLOWorld(path)


_confirm = None


def confirm_model():
    global _confirm
    with _model_lock:
        if _confirm is None:
            _confirm = _new_model(CONFIRM_PATH, CONFIRM_CLASSES)
        return _confirm


def _confirm_boxes(img, imgsz):
    with _model_lock:
        r = confirm_model().predict(img, conf=0.1, imgsz=imgsz, verbose=False, **_pkw())
    return [[(tuple(float(v) for v in bx), float(sc)) for bx, sc in
             zip(x.boxes.xyxy.cpu().numpy(), x.boxes.conf.cpu().numpy())] for x in r]


_head = None


def head_model():
    global _head
    with _model_lock:
        if _head is None:
            from ultralytics import YOLO
            _head = YOLO(HEAD_PATH)
        return _head


def head_refine(frame, dets, st: Settings):
    """Dùng mô hình tự huấn luyện (đầu có mũ / không mũ) để sửa kết luận của từng người."""
    if st.head_mode == "off" or not dets or not os.path.exists(HEAD_PATH):
        return
    with _model_lock:
        r = head_model().predict(frame, conf=0.25, imgsz=960, verbose=False, **_pkw())[0]
    heads = [(tuple(float(v) for v in b), float(c), int(k)) for b, c, k in
             zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]
    for d in dets:
        x1, y1, x2, y2 = d.box
        w, h = x2 - x1, y2 - y1
        cands = [hd for hd in heads if x1 <= (hd[0][0] + hd[0][2]) / 2 <= x2
                 and y1 - 0.15 * h <= (hd[0][1] + hd[0][3]) / 2 <= y1 + 0.35 * h]
        if not cands:
            continue
        box, conf, cls = max(cands, key=lambda x: x[1])
        if st.head_mode == "override" or conf >= st.head_sure:
            d.helmet = cls == 0
            d.head = box


_clip = None


def _clip_model():
    """CLIP ViT-B/32 + đặc trưng chữ cho 2 nhóm câu: mũ áo trùm đầu / đầu trần có tóc."""
    global _clip
    with _model_lock:
        if _clip is None:
            import torch, clip
            dev = "cuda" if _pkw()["device"] != "cpu" else "cpu"
            m, pre = clip.load("ViT-B/32", device=dev, download_root=os.path.join(ROOT, "weights", "clip"))
            hood = ["a person wearing a hood over the head", "a hooded jacket covering the head", "a raincoat hood covering the head"]
            hair = ["a person with bare head and visible hair", "the back of a head with black hair", "a person with long hair and no hat"]
            with torch.no_grad():
                tf = m.encode_text(clip.tokenize(hood + hair).to(dev)).float()
                tf /= tf.norm(dim=-1, keepdim=True)
            _clip = (m, pre, tf, dev, len(hood))
        return _clip


def _hood_crop(frame, hb):
    x1, y1, x2, y2 = hb
    s = max(x2 - x1, y2 - y1); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 + 0.3 * s
    H, W = frame.shape[:2]; a = 1.2 * s
    return frame[int(max(0, cy - a)):int(min(H, cy + a)), int(max(0, cx - a)):int(min(W, cx + a))]


def hood_scores(frame, head_boxes):
    """Điểm 'mũ áo trùm đầu' (0–1) cho từng vùng đầu."""
    if not head_boxes:
        return []
    import torch
    m, pre, tf, dev, nh = _clip_model()
    crops = [_hood_crop(frame, hb) for hb in head_boxes]
    valid = [pre(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops if c.size]
    if not valid:
        return [0.0] * len(head_boxes)
    ims = torch.stack(valid)
    with torch.no_grad(), _model_lock:
        f = m.encode_image(ims.to(dev)).float()
        f /= f.norm(dim=-1, keepdim=True)
        p = (100 * f @ tf.T).softmax(-1)[:, :nh].sum(-1).cpu().numpy()
    it = iter(p.tolist())
    return [next(it) if c.size else 0.0 for c in crops]


def hood_check(frame, dets, st: Settings):
    """Người chưa thấy mũ: nếu vùng đầu là mũ áo trùm đầu (không thấy tóc) -> d.hood = True."""
    if not st.hood_check:
        return
    todo = [d for d in dets if not d.helmet]
    for d, sc in zip(todo, hood_scores(frame, [d.head for d in todo])):
        d.hood = sc >= st.hood_thr


def load_model():
    """Model dùng chung cho ảnh (predict, không tracking)."""
    global _model
    with _model_lock:
        if _model is None:
            _model = _new_model()
        return _model


# --------------------------------------------------------------------------- matching
def _head_estimate(b):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    s = max(6.0, min(w * 0.5, h * 0.22))
    cx = (x1 + x2) / 2
    return (cx - s / 2, y1, cx + s / 2, y1 + s)


def _inter(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def match(persons, helmets, motos, st: Settings, frame_w: int = 0):
    """persons: list[(box, conf, tid)], helmets/motos: list[(box, conf)]
    -> list[Det] cho người + list helmet không gán được.
    Ghép toàn cục: cặp (người, nón) nào có nón gần tâm đầu nhất (tính theo bề rộng người)
    được ghép trước -> người đứng trước không "cướp" nón của người ngay phía sau."""
    keep = []
    for box, conf, tid in persons:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        if h < st.min_person_h:
            continue
        # người bị cắt ở mép khung (chỉ thấy một mẩu) -> bỏ qua
        if frame_w and (x1 <= 2 or x2 >= frame_w - 2) and w < 0.35 * h:
            continue
        if st.riders_only:
            parea = max(1.0, w * h)
            if not any(_inter(box, m[0]) / parea > 0.12 for m in motos):
                continue
        keep.append((box, conf, tid))

    pairs = []
    for i, (box, _, _) in enumerate(keep):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        head = _head_estimate(box)
        hcx, hcy = (head[0] + head[2]) / 2, (head[1] + head[3]) / 2
        for j, (hb, _) in enumerate(helmets):
            cx, cy = (hb[0] + hb[2]) / 2, (hb[1] + hb[3]) / 2
            hw = hb[2] - hb[0]
            # nón phải nằm đúng chỗ đầu: phía trên khung người, trong bề ngang, cỡ hợp lý
            if not (x1 <= cx <= x2):
                continue
            if not (y1 - 0.15 * h <= cy <= y1 + 0.28 * h):
                continue
            if hw > w * 1.0 or hw < w * 0.2:
                continue
            cost = math.hypot(cx - hcx, cy - hcy) / max(w, 1.0)
            if cost <= 0.6:
                pairs.append((cost, i, j))
    pairs.sort()
    p_used, h_used, got = set(), set(), {}
    for cost, i, j in pairs:
        if i in p_used or j in h_used:
            continue
        p_used.add(i); h_used.add(j); got[i] = j

    out = []
    for i, (box, conf, tid) in enumerate(keep):
        if i in got:
            out.append(Det(box, helmets[got[i]][0], tid, True, conf))
        else:
            out.append(Det(box, _head_estimate(box), tid, False, conf))
    loose = [h for j, h in enumerate(helmets) if j not in h_used and h[1] >= 0.4]
    return out, loose


def drop_uncertain(dets, frame_h, st: Settings):
    """Người quá nhỏ mà chưa thấy nón -> chưa đủ điểm ảnh để kết luận, bỏ qua."""
    lim = st.judge_ratio * frame_h
    return [d for d in dets if d.helmet or (d.box[3] - d.box[1]) >= lim]


def zoom_verify(frame, dets, st: Settings):
    """Người chưa thấy nón: cắt vùng đầu, phóng to rồi tìm nón lần nữa (bắt nón ở xa/nhỏ)."""
    H, W = frame.shape[:2]
    # chỉ người nhỏ/xa mới cần phóng to; người to thì lượt chính đã đủ rõ
    todo = [d for d in dets if not d.helmet and (d.box[3] - d.box[1]) < 0.4 * H]
    if not todo or not st.zoom_check:
        return
    crops, offs = [], []
    for d in todo:
        x1, y1, x2, y2 = d.box
        w, h = x2 - x1, y2 - y1
        cx1, cy1 = int(max(0, x1 - 0.2 * w)), int(max(0, y1 - 0.15 * h))
        cx2, cy2 = int(min(W, x2 + 0.2 * w)), int(min(H, y1 + 0.55 * h))
        if cx2 - cx1 < 4 or cy2 - cy1 < 4:
            crops.append(None); offs.append(None); continue
        crops.append(frame[cy1:cy2, cx1:cx2]); offs.append((cx1, cy1, cx2 - cx1, cy2 - cy1))
    valid = [c for c in crops if c is not None]
    if not valid:
        return
    model = load_model()
    with _model_lock:
        results = model.predict(valid, conf=0.1, imgsz=320, classes=[C_HELMET], verbose=False, **_pkw())
    conf_lists = _confirm_boxes(valid, 320) if st.confirm_helmet else [[] for _ in valid]
    it = iter(zip(results, conf_lists))
    for d, c, off in zip(todo, crops, offs):
        if c is None:
            continue
        r, cbs = next(it)
        if r.boxes is None or len(r.boxes) == 0:
            continue
        ox, oy, cw, ch = off
        best = None
        hs = [(tuple(float(v) for v in bx), float(sc)) for bx, sc in
              zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        cands = confirmed_helmets(hs, cbs, st, min_conf=max(0.35, st.conf_helmet))
        for bx, sc in cands:
            hx = (bx[0] + bx[2]) / 2 / cw
            hy = (bx[1] + bx[3]) / 2 / ch
            if 0.15 <= hx <= 0.85 and hy <= 0.75 and (best is None or sc > best[1]):
                best = (bx, sc)
        if best is not None:
            bx = best[0]
            d.helmet = True
            d.head = (ox + bx[0], oy + bx[1], ox + bx[2], oy + bx[3])


# --------------------------------------------------------------------------- drawing
_label_cache: dict = {}


def _label_img(text, col, fs):
    """Ảnh thanh nhãn (nền màu + chữ tiếng Việt) dựng bằng Pillow một lần rồi dùng lại."""
    key = (text, col, fs)
    im = _label_cache.get(key)
    if im is None:
        if len(_label_cache) > 3000:
            _label_cache.clear()
        font = _font(fs)
        pil = Image.new("RGB", (int(font.getlength(text)) + 8, fs + 5), col)
        ImageDraw.Draw(pil).text((4, 1), text, font=font, fill=(255, 255, 255))
        im = _label_cache[key] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return im


def draw_annotations(frame_bgr, dets, loose, tracks, scale=1.0):
    """Vẽ khung + nhãn tiếng Việt bằng OpenCV (nhãn chữ lấy từ cache). frame đã resize theo `scale`."""
    out = frame_bgr.copy()
    H, W = out.shape[:2]
    fs = max(11, int(W / 62))
    lw = max(1, int(W / 500)) + 1

    def label(box, text, col):
        bgr = tuple(int(c) for c in col[::-1])
        x1, y1, x2, y2 = [int(round(v * scale)) for v in box]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return
        roi = out[y1:y2, x1:x2]
        roi[:] = cv2.addWeighted(roi, 1 - 70 / 255, np.full_like(roi, bgr), 70 / 255, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), bgr, lw)
        li = _label_img(text, col, fs)
        lh, lwid = li.shape[:2]
        ty = y1 - lh - 1
        if ty < 0:
            ty = min(H - 1, y2 + 2)
        tx = max(0, min(x1, W - lwid))
        h2, w2 = min(lh, H - ty), min(lwid, W - tx)
        if h2 > 0 and w2 > 0:
            out[ty:ty + h2, tx:tx + w2] = li[:h2, :w2]

    for det in dets:
        tr = tracks.get(det.tid) if det.tid is not None else None
        stt = tr.state if tr else ("mu" if det.helmet else "chua_ro" if det.hood else "khong")
        sid = f" #{det.tid}" if det.tid is not None else ""
        if stt == "mu":
            label(det.head, f"Mũ bảo hiểm{sid}", GREEN)
        elif stt == "chua_ro":
            label(det.head, f"Trùm mũ áo – chưa rõ{sid}", YELLOW)
        else:
            label(det.head, f"Không bảo hiểm{sid}", RED)
    for hb, _ in loose:
        label(hb, "Mũ bảo hiểm", GREEN)
    return out


class TikTokCanvas:
    """Khung 9:16: tiêu đề neon + video đã vẽ (trên) + video gốc (dưới) + thống kê."""

    W, H = 1080, 1920
    HEADER = 470
    FOOTER = 190
    GAP = 18

    def __init__(self, src_w, src_h, title, subtitle):
        avail = self.H - self.HEADER - self.FOOTER - self.GAP
        self.scale = min(self.W / src_w, (avail / 2) / src_h)
        self.pw, self.ph = int(src_w * self.scale) // 2 * 2, int(src_h * self.scale) // 2 * 2
        self.px = (self.W - self.pw) // 2
        self.top_y = self.HEADER
        self.bot_y = self.HEADER + self.ph + self.GAP
        self.base = self._make_base(title, subtitle)
        self.font_stat = _font(46)
        self.font_small_stat = _font(38)
        self.font_small = _font(28, bold=False)
        self._footer = {}

    def _make_base(self, title, subtitle):
        rnd = random.Random(7)
        img = Image.new("RGB", (self.W, self.H), (4, 8, 10))
        # nền header: gradient xanh đậm
        grad = np.zeros((self.HEADER, self.W, 3), np.uint8)
        for y in range(self.HEADER):
            t = y / self.HEADER
            grad[y, :] = (int(4 + 10 * t), int(20 + 60 * t), int(18 + 30 * t))
        img.paste(Image.fromarray(grad), (0, 0))
        # mạng lưới điểm nối
        net = Image.new("RGBA", (self.W, self.HEADER), (0, 0, 0, 0))
        nd = ImageDraw.Draw(net)
        pts = [(rnd.randint(0, self.W), rnd.randint(0, self.HEADER - 60)) for _ in range(38)]
        for i, p in enumerate(pts):
            for q in pts[i + 1:]:
                if math.dist(p, q) < 260:
                    nd.line([p, q], fill=(60, 255, 150, 70), width=2)
        for p in pts:
            r = rnd.choice([3, 4, 6])
            nd.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(120, 255, 180, 200))
        img.paste(net, (0, 0), net)
        # tiêu đề neon có glow
        lines = title.split("\n")
        tf = _font(78)
        txt = Image.new("RGBA", (self.W, self.HEADER), (0, 0, 0, 0))
        td = ImageDraw.Draw(txt)
        y = self.HEADER - 90 - len(lines) * 96
        for ln in lines:
            w = td.textlength(ln, font=tf)
            td.text(((self.W - w) / 2, y), ln, font=tf, fill=NEON + (255,))
            y += 96
        sf = _font(34, bold=False)
        w = td.textlength(subtitle, font=sf)
        td.text(((self.W - w) / 2, y + 8), subtitle, font=sf, fill=(170, 255, 200, 255))
        glow = txt.filter(ImageFilter.GaussianBlur(14))
        img.paste(glow, (0, 0), glow)
        img.paste(glow, (0, 0), glow)
        white_core = Image.new("RGBA", txt.size, (0, 0, 0, 0))
        wc = np.array(txt)
        wc[..., :3] = np.clip(wc[..., :3].astype(int) + 90, 0, 255)
        white_core = Image.fromarray(wc)
        img.paste(white_core, (0, 0), white_core)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def _footer_img(self, n_ok, n_bad, n_unk=0):
        key = (n_ok, n_bad, n_unk)
        im = self._footer.get(key)
        if im is None:
            strip = self.base[self.H - self.FOOTER:].copy()
            img = Image.fromarray(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(img)
            parts = [(f"● Có mũ: {n_ok}", GREEN), (f"● Không mũ: {n_bad}", RED)]
            if n_unk:
                parts.append((f"● Chưa rõ: {n_unk}", YELLOW))
            font = self.font_stat if len(parts) == 2 else self.font_small_stat
            ws = [d.textlength(t, font=font) for t, _ in parts]
            x = (self.W - (sum(ws) + 50 * (len(parts) - 1))) / 2
            for (t, col), w in zip(parts, ws):
                d.text((x, 40), t, font=font, fill=col); x += w + 50
            im = self._footer[key] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        return im

    def compose(self, annotated, original, n_ok, n_bad, n_unk=0):
        c = self.base.copy()
        c[self.top_y:self.top_y + self.ph, self.px:self.px + self.pw] = annotated
        c[self.bot_y:self.bot_y + self.ph, self.px:self.px + self.pw] = original
        c[self.H - self.FOOTER:] = self._footer_img(n_ok, n_bad, n_unk)
        return c


# --------------------------------------------------------------------------- detection
def _box_iou(a, b):
    i = _inter(a, b)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def confirmed_helmets(helmets, confirms, st: Settings, min_conf=None):
    """Giữ ứng viên mũ đủ chắc, hoặc được lớp 'safety/crash helmet' xác nhận ở cùng vị trí."""
    lo = st.conf_helmet if min_conf is None else min_conf
    out = []
    for hb, sc in helmets:
        if sc < lo:
            continue
        if (not st.confirm_helmet or sc >= st.helmet_sure
                or any(_box_iou(hb, cb) >= 0.3 for cb, _ in confirms)):
            out.append((hb, sc))
    return out


def _confirm_on_crops(frame, boxes, st: Settings):
    """Lượt xác nhận chỉ trên ô vuông quanh từng ứng viên mũ chưa chắc (thay vì cả khung hình)."""
    H, W = frame.shape[:2]
    crops, offs = [], []
    for x1, y1, x2, y2 in boxes:
        side = max(48.0, st.confirm_pad * max(x2 - x1, y2 - y1))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        c, d = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
        if c - a < 4 or d - b < 4:
            continue
        crops.append(frame[b:d, a:c]); offs.append((a, b))
    if not crops:
        return []
    out = []
    for (a, b), lst in zip(offs, _confirm_boxes(crops, st.confirm_imgsz)):
        out += [((bx[0] + a, bx[1] + b, bx[2] + a, bx[3] + b), sc) for bx, sc in lst]
    return out


def _split(res, st: Settings, frame=None):
    """Tách kết quả thành người / mũ (đã xác nhận) / xe máy. Cần `frame` để chạy lượt xác nhận."""
    persons, helmets, motos = [], [], []
    b = res.boxes
    if b is None or len(b) == 0:
        return persons, helmets, motos
    xyxy = b.xyxy.cpu().numpy()
    cls = b.cls.cpu().numpy().astype(int)
    conf = b.conf.cpu().numpy()
    ids = b.id.cpu().numpy().astype(int) if b.id is not None else [None] * len(cls)
    for bx, c, s, i in zip(xyxy, cls, conf, ids):
        bx = tuple(float(v) for v in bx)
        if c == C_PERSON and s >= st.conf_person:
            persons.append((bx, float(s), None if i is None else int(i)))
        elif c == C_HELMET:
            helmets.append((bx, float(s)))
        elif c == C_MOTO and s >= 0.2:
            motos.append((bx, float(s)))
    confirms = []
    unsure = [hb for hb, sc in helmets if st.conf_helmet <= sc < st.helmet_sure]
    need = bool(unsure)
    if st.confirm_helmet and need and frame is not None:
        confirms = (_confirm_on_crops(frame, unsure, st) if st.confirm_mode == "crop"
                    else _confirm_boxes(frame, st.imgsz)[0])
    elif st.confirm_helmet and need:
        raise ValueError("_split cần frame để xác nhận mũ")
    return persons, confirmed_helmets(helmets, confirms, st), motos


def detect_image(img_bgr, st: Settings | None = None):
    st = st or Settings()
    model = load_model()
    with _model_lock:
        res = model.predict(img_bgr, conf=0.1, imgsz=st.imgsz, verbose=False, **_pkw())[0]
    persons, helmets, motos = _split(res, st, img_bgr)
    dets, loose = match(persons, helmets, motos, st, img_bgr.shape[1])
    zoom_verify(img_bgr, dets, st)
    head_refine(img_bgr, dets, st)
    hood_check(img_bgr, dets, st)
    dets = drop_uncertain(dets, img_bgr.shape[0], st)
    scale = max(1.0, 960 / img_bgr.shape[1])
    big = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else img_bgr
    out = draw_annotations(big, dets, loose, {}, scale)
    n_ok = sum(d.helmet for d in dets) + len(loose)
    n_unk = sum(d.hood and not d.helmet for d in dets)
    n_bad = sum(not d.helmet and not d.hood for d in dets)
    st_of = lambda d: "mu" if d.helmet else "chua_ro" if d.hood else "khong"
    return out, {"co_non": n_ok, "khong_non": n_bad, "chua_ro": n_unk, "tong": n_ok + n_bad + n_unk,
                 "chi_tiet": [{"box": [round(v) for v in d.box], "co_non": d.helmet, "trang_thai": st_of(d),
                               "conf": round(d.conf, 2)} for d in dets]}


def _ffmpeg():
    return shutil.which("ffmpeg")


class Pipeline:
    """Xử lý từng khung (dùng chung cho xử lý file và chế độ realtime). Có đo thời gian từng bước."""

    def __init__(self, st: Settings, W: int, H: int):
        self.st, self.W, self.H = st, W, H
        self.model = _new_model()  # model riêng -> tracker/ID bắt đầu lại từ đầu
        self.tracks: dict[int, Track] = {}
        self.prof = defaultdict(float)
        self.n = 0

    def step(self, frame, t):
        st, p = self.st, self.prof
        t0 = time.perf_counter()
        res = self.model.track(frame, persist=True, conf=0.1, imgsz=st.imgsz,
                               tracker="bytetrack.yaml", verbose=False, **_pkw())[0]
        t1 = time.perf_counter()
        persons, helmets, motos = _split(res, st, frame)
        t2 = time.perf_counter()
        dets, loose = match(persons, helmets, motos, st, self.W)
        # người đã theo dõi đủ lâu: không phóng to mỗi khung, chỉ kiểm tra lại theo chu kỳ
        skip = set()
        if st.recheck_every > 1 and self.n % st.recheck_every:
            for d in dets:
                tr = self.tracks.get(d.tid) if d.tid is not None else None
                if not d.helmet and tr is not None and tr.frames >= 8:
                    skip.add(id(d))
        zoom_verify(frame, [d for d in dets if id(d) not in skip], st)
        head_refine(frame, dets, st)
        hood_check(frame, [d for d in dets if id(d) not in skip], st)
        dets = drop_uncertain(dets, self.H, st)
        t3 = time.perf_counter()
        for d in dets:
            if d.tid is None:
                continue
            tr = self.tracks.get(d.tid)
            if tr is None:
                tr = self.tracks[d.tid] = Track(d.tid, first_t=t)
            if id(d) in skip:      # không kiểm tra lại khung này -> không thêm quan sát, giữ nhãn cũ
                tr.last_t = t
                continue
            tr.add(d.helmet, t, d.hood)
        p["phat_hien"] += t1 - t0
        p["xac_nhan"] += t2 - t1
        p["phong_to"] += t3 - t2
        self.n += 1
        return dets, loose

    def counts(self):
        conf_tr = [tr for tr in self.tracks.values() if tr.frames >= self.st.min_frames]
        states = [tr.final_state for tr in conf_tr]
        return states.count("mu"), states.count("khong"), states.count("chua_ro")

    def ms_per_stage(self):
        return {k: round(1000 * v / max(1, self.n), 1) for k, v in self.prof.items()}


def process_video(src, dst, st: Settings | None = None, progress=None, cancel=None):
    """Xử lý video. progress(phan_tram: float, thong_diep: str). Trả về dict thống kê."""
    st = st or Settings()
    t_start = time.perf_counter()
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if st.max_seconds and st.max_seconds > 0:
        total = min(total, int(st.max_seconds * fps)) if total else int(st.max_seconds * fps)

    # khung vẽ: phóng to video nhỏ cho chữ nét
    canvas = None
    if st.layout == "tiktok":
        canvas = TikTokCanvas(W, H, st.title, st.subtitle)
        vis_size = (canvas.pw, canvas.ph)
        out_size = (canvas.W, canvas.H)
    else:
        k = max(1.0, 1080 / W)
        vis_size = out_size = (int(W * k) // 2 * 2, int(H * k) // 2 * 2)
    ann_scale = vis_size[0] / W

    tmpdir = tempfile.mkdtemp(prefix="helmet_")
    raw_path = os.path.join(tmpdir, "raw.avi")
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"MJPG"), fps, out_size)
    pipe = Pipeline(st, W, H)
    tracks = pipe.tracks

    # ghép khung 9:16 + ghi file ở luồng riêng để không chặn bước phát hiện
    import queue as _queue
    wq: "_queue.Queue" = _queue.Queue(maxsize=16)
    wq_err: list = []

    def _writer():
        while True:
            item = wq.get()
            if item is None:
                return
            ann, src_vis, n_ok, n_bad, n_unk = item
            try:
                writer.write(canvas.compose(ann, src_vis, n_ok, n_bad, n_unk) if canvas else ann)
            except Exception as e:  # noqa: BLE001  - không để luồng ghi chết làm treo hàng đợi
                wq_err.append(e)

    wth = threading.Thread(target=_writer, daemon=True)
    wth.start()
    timeline = []  # mỗi giây: số người có/không nón đang thấy
    last = ([], [])
    idx = 0
    sec_bucket = {"ok": set(), "bad": set(), "unk": set()}
    try:
        while True:
            if cancel and cancel():
                raise RuntimeError("Đã huỷ")
            ok, frame = cap.read()
            if not ok or (total and idx >= total):
                break
            t = idx / fps
            if idx % max(1, st.stride) == 0:
                last = pipe.step(frame, t)
            dets, loose = last
            for d in dets:
                tr = tracks.get(d.tid)
                if tr and tr.frames >= st.min_frames:
                    sec_bucket[{"mu": "ok", "khong": "bad", "chua_ro": "unk"}[tr.state]].add(d.tid)

            tv = time.perf_counter()
            src_vis = frame if vis_size == (W, H) else cv2.resize(
                frame, vis_size, interpolation=cv2.INTER_LINEAR)
            ann = draw_annotations(src_vis, dets, loose, tracks, ann_scale)
            pipe.prof["ve"] += time.perf_counter() - tv
            wq.put((ann, src_vis, *pipe.counts()))

            if (idx + 1) % int(round(fps)) == 0:
                timeline.append({"t": round(t, 1), "co_non": len(sec_bucket["ok"]),
                                 "khong_non": len(sec_bucket["bad"]), "chua_ro": len(sec_bucket["unk"])})
                sec_bucket = {"ok": set(), "bad": set(), "unk": set()}
            idx += 1
            if progress and idx % 5 == 0:
                progress(min(95.0, 95.0 * idx / max(1, total)), f"Khung {idx}/{total}")
    finally:
        wq.put(None)
        wth.join()
        cap.release()
        writer.release()
    t_proc = time.perf_counter() - t_start
    if wq_err:
        raise RuntimeError(f"Lỗi ghi video: {wq_err[0]}")

    if progress:
        progress(96.0, "Đang mã hoá H.264…")
    ff = _ffmpeg()
    if ff:
        cmd = [ff, "-y", "-v", "error", "-i", raw_path]
        if st.keep_audio:
            cmd += ["-i", src, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", dst]
        subprocess.run(cmd, check=True)
    else:  # không có ffmpeg: xuất mp4v (một số trình duyệt không phát được)
        cap2 = cv2.VideoCapture(raw_path)
        w2 = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)
        while True:
            ok, f = cap2.read()
            if not ok:
                break
            w2.write(f)
        cap2.release()
        w2.release()
    shutil.rmtree(tmpdir, ignore_errors=True)

    people = [tr for tr in tracks.values() if tr.frames >= st.min_frames]
    states = [tr.final_state for tr in people]
    n_ok, n_unk = states.count("mu"), states.count("chua_ro")
    stats = {
        "tong_nguoi": len(people),
        "co_non": n_ok,
        "khong_non": states.count("khong"),
        "chua_ro": n_unk,
        "ti_le_co_non": round(100 * n_ok / len(people), 1) if people else 0,
        "so_khung": idx,
        "fps": round(fps, 2),
        "thoi_luong": round(idx / fps, 2),
        "timeline": timeline,
        "nguoi": sorted(({"id": tr.tid, "co_non": tr.final_helmet, "trang_thai": tr.final_state, "so_khung": tr.frames,
                          "tu": round(tr.first_t, 1), "den": round(tr.last_t, 1)} for tr in people),
                        key=lambda x: x["tu"]),
        "cai_dat": asdict(st),
        "toc_do": {
            "thiet_bi": device_name(),
            "giay_xu_ly_khung": round(t_proc, 2),
            "ms_moi_khung": round(1000 * t_proc / max(1, idx), 1),
            "fps_xu_ly": round(idx / t_proc, 1) if t_proc else 0,
            "lan_realtime": round((idx / fps) / t_proc, 2) if t_proc else 0,
            "ms_tung_buoc": {**pipe.ms_per_stage(), "ve": round(1000 * pipe.prof["ve"] / max(1, idx), 1)},
        },
    }
    if progress:
        progress(100.0, "Xong")
    return stats
