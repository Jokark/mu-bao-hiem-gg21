import sys, json, cv2
sys.path.insert(0, '.')
import helmet_core as hc
items = {i['id']: i for i in json.load(open('eval/items.json'))}
st = hc.Settings(confirm_helmet=False); m = hc.load_model(); out = []
for iid in [29, 30, 37]:
    it = items[iid]; f = cv2.imread(f"eval/frame_{it['clip']}_{it['t']}.png")
    r = m.predict(f, conf=0.1, imgsz=960, verbose=False)[0]
    P, Hh, M = hc._split(r, st, f); dets, _ = hc.match(P, Hh, M, st, f.shape[1])
    d = min(dets, key=lambda d: sum(abs(a - b) for a, b in zip(d.box, it['box'])))
    x1, y1, x2, y2 = d.box; w, h = x2 - x1, y2 - y1; hb = d.head
    print(iid, 'person', [int(v) for v in d.box], 'w,h', int(w), int(h), 'helmet', [int(v) for v in hb], 'hw', int(hb[2]-hb[0]),
          'rel cx', round(((hb[0]+hb[2])/2 - x1)/w, 2), 'rel cy', round(((hb[1]+hb[3])/2 - y1)/h, 2), 'hw/w', round((hb[2]-hb[0])/w, 2))
    v = f.copy(); cv2.rectangle(v, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2); cv2.rectangle(v, (int(hb[0]), int(hb[1])), (int(hb[2]), int(hb[3])), (0, 255, 0), 2)
    for p in P: cv2.rectangle(v, (int(p[0][0]), int(p[0][1])), (int(p[0][2]), int(p[0][3])), (200, 200, 0), 1)
    a, b = max(0, int(y1 - 60)), int(min(f.shape[0], y2)); out.append(cv2.resize(v[a:b, max(0, int(x1 - 120)):int(min(f.shape[1], x2 + 120))], (420, 300)))
import numpy as np; cv2.imwrite('eval/dbg3.jpg', np.hstack(out))
