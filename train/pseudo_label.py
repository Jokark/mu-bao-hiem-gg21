"""Gán nhãn sơ bộ cho khung hình thu từ camera trực tiếp, bằng chính pipeline hiện tại ("thầy").

Lớp:  0 = dau_co_mu (đầu đội mũ)   1 = dau_khong_mu (đầu không đội mũ)
Chỉ giữ ca CHẮC CHẮN; người chưa chắc bị tô xám vùng đầu để mô hình mới không học nhầm.
Xuất: train/dataset/{images,labels}/{train,val}, train/review/*.jpg (ảnh để người rà nhãn), train/pseudo.json

    python train/pseudo_label.py ../yt_data/frames
"""
import glob, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import helmet_core as hc

SRC = sys.argv[1]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
REV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review")
MIN_HEAD = 18          # cạnh đầu tối thiểu (px, ảnh gốc) để gán nhãn
SURE_HELMET = 0.30     # mũ phải có độ tin cậy >= 0.30 (và đã qua xác nhận chéo)

st = hc.Settings(imgsz=1280)
m = hc.load_model()
files = sorted(glob.glob(os.path.join(SRC, "*.jpg")))
n_val = max(1, len(files) // 7)
records, crops = [], []
for k, fp in enumerate(files):
    f = cv2.imread(fp); H, W = f.shape[:2]
    r = m.predict(f, conf=0.1, imgsz=st.imgsz, verbose=False, **hc._pkw())[0]
    raw_helmets = [tuple(map(float, b)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()) if int(c) == hc.C_HELMET]
    P, Hh, M = hc._split(r, st, f)
    conf_of = {hb: sc for hb, sc in Hh}
    dets, _ = hc.match(P, Hh, M, st, W)
    hc.zoom_verify(f, dets, st)
    img = f.copy(); labels = []
    for d in dets:
        hb = d.head
        side = max(hb[2] - hb[0], hb[3] - hb[1])
        cls = None
        if d.helmet and side >= MIN_HEAD and conf_of.get(hb, 1.0) >= SURE_HELMET:
            cls = 0
        elif not d.helmet and side >= MIN_HEAD and (d.box[3] - d.box[1]) >= 0.12 * H:
            ex = (hb[0] - side, hb[1] - side, hb[2] + side, hb[3] + side)
            if not any(hc._inter(ex, rh) > 0 for rh in raw_helmets):   # quanh đầu không có ứng viên mũ nào
                cls = 1
        if cls is None:   # chưa chắc -> tô xám vùng đầu (mở rộng)
            x1, y1, x2, y2 = [int(v) for v in (hb[0] - 0.4 * side, hb[1] - 0.4 * side, hb[2] + 0.4 * side, hb[3] + 0.4 * side)]
            img[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 114
            continue
        labels.append((cls, hb))
    split = "val" if k % 7 == 3 else "train"
    name = os.path.splitext(os.path.basename(fp))[0]
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(OUT, sub, split), exist_ok=True)
    cv2.imwrite(os.path.join(OUT, "images", split, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(OUT, "labels", split, name + ".txt"), "w") as fh:
        for cls, (x1, y1, x2, y2) in labels:
            fh.write(f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
    for cls, hb in labels:
        records.append({"id": len(records), "file": name, "split": split, "cls": cls, "box": [round(v, 1) for v in hb]})
        x1, y1, x2, y2 = hb; s = max(x2 - x1, y2 - y1) * 1.6; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        c = f[int(max(0, cy - s)):int(min(H, cy + s)), int(max(0, cx - s)):int(min(W, cx + s))]
        c = cv2.resize(c, (120, 120), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(c, (0, 0), (119, 119), (60, 200, 60) if cls == 0 else (60, 60, 230), 3)
        tile = np.full((140, 120, 3), 255, np.uint8); tile[:120] = c
        cv2.putText(tile, str(records[-1]["id"]), (3, 136), 0, 0.5, (0, 0, 0), 1)
        crops.append(tile)
    print(f"\r{k + 1}/{len(files)} nhãn={len(records)}", end="", flush=True)

os.makedirs(REV, exist_ok=True)
for f in glob.glob(os.path.join(REV, "*.jpg")):
    os.remove(f)
for i in range(0, len(crops), 60):
    ch = crops[i:i + 60]; ch += [np.full((140, 120, 3), 255, np.uint8)] * (-len(ch) % 12)
    cv2.imwrite(os.path.join(REV, f"sheet_{i // 60:02d}.jpg"), np.vstack([np.hstack(ch[j:j + 12]) for j in range(0, len(ch), 12)]))
json.dump(records, open(os.path.join(os.path.dirname(REV), "pseudo.json"), "w"), indent=0)
with open(os.path.join(os.path.dirname(OUT), "data.yaml"), "w", encoding="utf-8") as fh:
    fh.write(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: dau_co_mu\n  1: dau_khong_mu\n")
print(f"\nxong: {len(files)} ảnh, {len(records)} nhãn (mũ={sum(r['cls'] == 0 for r in records)}, không mũ={sum(r['cls'] == 1 for r in records)})")
