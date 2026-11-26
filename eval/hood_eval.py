"""Bộ mẫu 'trùm mũ áo' (22 ca) và 'không mũ' (42 người) – đo khả năng tách hai loại bằng YOLO-World ('hood') và CLIP.
Ghi điểm từng mẫu vào results/hood_scores.json."""
import json, os, sys, cv2, numpy as np
sys.path.insert(0, '.')
import helmet_core as hc

HOOD_V12 = [4, 9]
HOOD_CAM = [27, 46, 69, 118, 122, 128, 141, 147]
HOOD_TRAIN = [10, 21, 470, 486, 696, 766, 773, 782, 1145, 1273, 1522, 1639]   # ca trùm đầu đã bỏ khi rà nhãn train
samples = []   # (nhóm, nhãn T/N, ảnh, khung đầu)
v12 = {i['id']: i for i in json.load(open('eval/items.json'))}; l12 = json.load(open('eval/labels.json'))
for i, it in v12.items():
    lab = 'T' if i in HOOD_V12 else l12[str(i)]
    if lab in ('T', 'N'):
        samples.append(('v12', lab, f"eval/frame_{it['clip']}_{it['t']}.png", hc._head_estimate(it['box'])))
cam = {i['id']: i for i in json.load(open('eval_cam/items.json'))}; lc = json.load(open('eval_cam/labels.json'))
for i, it in cam.items():
    lab = 'T' if i in HOOD_CAM else lc[str(i)]
    if lab in ('T', 'N'):
        samples.append(('cam', lab, f"eval_cam/{it['file']}", hc._head_estimate(it['box'])))
ps = {r['id']: r for r in json.load(open('train/pseudo.json'))}
for i in HOOD_TRAIN:
    r = ps[i]; samples.append(('train', 'T', f"../yt_data/frames_day/{r['file']}.jpg", tuple(r['box'])))

def crop(f, hb):
    x1, y1, x2, y2 = hb; s = max(x2 - x1, y2 - y1); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 + 0.3 * s
    H, W = f.shape[:2]; a = 1.2 * s
    return f[int(max(0, cy - a)):int(min(H, cy + a)), int(max(0, cx - a)):int(min(W, cx + a))]

# YOLO-World 'hood'
from ultralytics import YOLOWorld
yw = YOLOWorld('models/yolov8s-worldv2.pt'); yw.set_classes(['hood', 'hooded jacket'])
# CLIP
import torch, clip
from PIL import Image
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
cm, pre = clip.load('ViT-B/32', device=dev, download_root='weights/clip')
HOOD_P = ['a person wearing a hood over the head', 'a hooded jacket covering the head', 'a raincoat hood covering the head']
HAIR_P = ['a person with bare head and visible hair', 'the back of a head with black hair', 'a person with long hair and no hat']
with torch.no_grad():
    tf = cm.encode_text(clip.tokenize(HOOD_P + HAIR_P).to(dev)).float(); tf /= tf.norm(dim=-1, keepdim=True)
out = []
for grp, lab, path, hb in samples:
    f = cv2.imread(path); c = crop(f, hb)
    r = yw.predict(c, conf=0.05, imgsz=320, verbose=False, **hc._pkw())[0]
    hood_yw = max([float(s) for s in r.boxes.conf.cpu().numpy()], default=0.0)
    with torch.no_grad():
        im = cm.encode_image(pre(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(dev)).float(); im /= im.norm(dim=-1, keepdim=True)
        p = (100 * im @ tf.T).softmax(-1)[0]
    out.append({'nhom': grp, 'nhan': lab, 'yw_hood': round(hood_yw, 3), 'clip_hood': round(float(p[:3].sum()), 3)})
json.dump(out, open('results/hood_scores.json', 'w'), indent=0)
T = [o for o in out if o['nhan'] == 'T']; N = [o for o in out if o['nhan'] == 'N']
print('T', len(T), 'N', len(N))
for key in ('yw_hood', 'clip_hood'):
    for th in (0.3, 0.5, 0.6, 0.7, 0.8):
        print(f"{key} >= {th}: bắt được trùm {sum(o[key] >= th for o in T)}/{len(T)} | người không mũ bị đổi nhầm {sum(o[key] >= th for o in N)}/{len(N)}")
