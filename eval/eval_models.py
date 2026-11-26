import sys, json, time, cv2
sys.path.insert(0, '.')
import helmet_core as hc
from ultralytics import YOLOWorld
items = json.load(open('eval/items.json')); lab = json.load(open('eval/labels.json'))
def iou(a, b):
    i = hc._inter(a, b); return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
res = {}
for size in sys.argv[1:]:
    base = f'models/yolov8{size}-worldv2.pt'; fixed = f'models/helmet-world-{size}.pt'
    import os
    if not os.path.exists(fixed):
        mm = YOLOWorld(base); mm.set_classes(hc.CLASSES); mm.save(fixed)
    m = YOLOWorld(fixed); hc._model = m  # zoom_verify dùng cùng model
    for imgsz in (960, 1280):
        st = hc.Settings(imgsz=imgsz, confirm_helmet=False); cache = {}; ok = miss = 0; tp = fp = fn = 0; t_tot = 0; nf = 0
        for it in items:
            g = lab[str(it['id'])]
            if g == 'X': continue
            key = (it['clip'], it['t'])
            if key not in cache:
                f = cv2.imread(f"eval/frame_{it['clip']}_{it['t']}.png"); t0 = time.time()
                r = m.predict(f, conf=0.1, imgsz=imgsz, verbose=False)[0]
                P, Hh, M = hc._split(r, st, f); dets, _ = hc.match(P, Hh, M, st, f.shape[1]); hc.zoom_verify(f, dets, st)
                t_tot += time.time() - t0; nf += 1; cache[key] = dets
            dets = cache[key]
            best = max(dets, key=lambda d: iou(d.box, it['box']), default=None)
            if best is None or iou(best.box, it['box']) < 0.4: miss += 1; continue
            pred = 'H' if best.helmet else 'N'; ok += pred == g
            tp += g == 'N' and pred == 'N'; fp += g == 'H' and pred == 'N'; fn += g == 'N' and pred == 'H'
        n = 61; P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
        res[f'{size}_{imgsz}'] = dict(dung=ok, bo_sot_nguoi=miss, acc_tren_61=round(ok / n, 3), P=round(P, 3), R=round(R, 3),
                                     F1=round(2 * P * R / max(1e-9, P + R), 3), ms_khung=round(1000 * t_tot / nf))
        print(size, imgsz, res[f'{size}_{imgsz}'], flush=True)
json.dump(res, open(f'eval/models_{"_".join(sys.argv[1:])}.json', 'w'), indent=1)
