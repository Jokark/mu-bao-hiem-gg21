import sys, json, cv2
sys.path.insert(0, '.')
import helmet_core as hc
items = json.load(open('eval/items.json')); lab = json.load(open('eval/labels.json'))
m = hc.load_model(); st0 = hc.Settings(confirm_helmet=False); st1 = hc.Settings()
for it in items:
    if lab[str(it['id'])] == 'X': continue
    f = cv2.imread(f"eval/frame_{it['clip']}_{it['t']}.png"); r = m.predict(f, conf=0.1, imgsz=960, verbose=False)[0]
    res = []
    for st in (st0, st1):
        P, Hh, M = hc._split(r, st, f); d, _ = hc.match(P, Hh, M, st, f.shape[1]); hc.zoom_verify(f, d, st)
        res.append(max(d, key=lambda x: hc._box_iou(x.box, it['box'])))
    if res[0].helmet != res[1].helmet:
        hb = res[0].head; b = r.boxes
        conf = [(int(c), round(float(s), 2), round(hc._box_iou(hb, tuple(map(float, bx))), 2)) for bx, c, s in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()) if int(c) in (1, 3, 4) and hc._inter(hb, tuple(map(float, bx))) > 0]
        print(it['id'], lab[str(it['id'])], 'old', res[0].helmet, 'new', res[1].helmet, conf)
