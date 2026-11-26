import sys, json, cv2
sys.path.insert(0, '.')
import helmet_core as hc
from ultralytics import YOLOWorld
items = json.load(open('eval/items.json')); lab = json.load(open('eval/labels.json'))
def iou(a, b):
    i = hc._inter(a, b); return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
frames = {}
for it in items: frames.setdefault((it['clip'], it['t']), cv2.imread(f"eval/frame_{it['clip']}_{it['t']}.png"))
out = {}
for prompt in ['motorcycle helmet', 'safety helmet', 'crash helmet']:
    m = YOLOWorld('models/yolov8s-worldv2.pt'); m.set_classes(['person', prompt, 'motorcycle']); hc._model = m; st = hc.Settings(conf_helmet=0.1, confirm_helmet=False)
    cache = {}
    for it in items:
        if lab[str(it['id'])] == 'X': continue
        k = (it['clip'], it['t'])
        if k not in cache:
            f = frames[k]; r = m.predict(f, conf=0.1, imgsz=960, verbose=False)[0]
            P, Hh, M = hc._split(r, st, f); d, _ = hc.match(P, Hh, M, st, f.shape[1]); cache[k] = (d, Hh)
        d, Hh = cache[k]; best = max(d, key=lambda x: iou(x.box, it['box']))
        conf = max((h[1] for h in Hh if h[0] == best.head), default=0) if best.helmet else 0
        out.setdefault(it['id'], {'gt': lab[str(it['id'])]})[prompt] = round(conf, 2)
json.dump(out, open('eval/combo.json', 'w'), indent=0)
for k, v in out.items(): print(k, v)
