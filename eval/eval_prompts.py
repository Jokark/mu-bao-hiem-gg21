import sys, json, cv2
sys.path.insert(0, '.')
import helmet_core as hc
from ultralytics import YOLOWorld
items = json.load(open('eval/items.json')); lab = json.load(open('eval/labels.json'))
def iou(a, b):
    i = hc._inter(a, b); return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
frames = {}
for it in items: frames.setdefault((it['clip'], it['t']), cv2.imread(f"eval/frame_{it['clip']}_{it['t']}.png"))
def run(helmet_prompt, aug=False, extra=None):
    m = YOLOWorld('models/yolov8s-worldv2.pt'); cls = ['person', helmet_prompt, 'motorcycle'] + (extra or []); m.set_classes(cls)
    hc._model = m; st = hc.Settings(confirm_helmet=False); ok = miss = fpN = fnN = 0; cache = {}
    for it in items:
        g = lab[str(it['id'])]
        if g == 'X': continue
        k = (it['clip'], it['t'])
        if k not in cache:
            f = frames[k]; r = m.predict(f, conf=0.1, imgsz=960, verbose=False, augment=aug, agnostic_nms=bool(extra))[0]
            P, Hh, M = hc._split(r, st, f); d, _ = hc.match(P, Hh, M, st, f.shape[1]); hc.zoom_verify(f, d, st); cache[k] = d
        best = max(cache[k], key=lambda d: iou(d.box, it['box']), default=None)
        if best is None or iou(best.box, it['box']) < 0.4: miss += 1; continue
        pred = 'H' if best.helmet else 'N'; ok += pred == g; fpN += g == 'H' and pred == 'N'; fnN += g == 'N' and pred == 'H'
    print(f'{helmet_prompt!r:28} aug={aug!s:5} extra={extra}: dung={ok}/61 sot_nguoi={miss} bao_nham_khong_mu={fpN} bo_sot_khong_mu={fnN}', flush=True)
run('motorcycle helmet')
run('motorcycle helmet', aug=True)
for p in ['helmet', 'crash helmet', 'motorbike helmet', 'safety helmet']: run(p)
run('motorcycle helmet', extra=['black hair'])
run('motorcycle helmet', extra=['back of head with hair'])
