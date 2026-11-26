import sys, json, cv2
sys.path.insert(0, '.')
import helmet_core as hc
items = json.load(open('eval/items.json')); lab = json.load(open('eval/labels.json'))
frames = {}
for it in items: frames.setdefault((it['clip'], it['t']), cv2.imread(f"eval/frame_{it['clip']}_{it['t']}.png"))
m = hc.load_model(); res = {}
for name, kw in [('cu (khong xac nhan)', dict(confirm_helmet=False)),
                 ('moi conf=0.20', dict()), ('moi conf=0.15', dict(conf_helmet=0.15)), ('moi conf=0.10', dict(conf_helmet=0.10))]:
    st = hc.Settings(**kw); cache = {}; rows = []
    for it in items:
        g = lab[str(it['id'])]
        if g == 'X': continue
        k = (it['clip'], it['t'])
        if k not in cache:
            f = frames[k]; r = m.predict(f, conf=0.1, imgsz=960, verbose=False)[0]
            P, Hh, M = hc._split(r, st, f); d, _ = hc.match(P, Hh, M, st, f.shape[1]); hc.zoom_verify(f, d, st); cache[k] = d
        best = max(cache[k], key=lambda d: hc._box_iou(d.box, it['box']))
        rows.append((g, 'H' if best.helmet else 'N', hc._box_iou(best.box, it['box']) >= 0.4))
    ok = sum(g == p for g, p, _ in rows); tp = sum(g == 'N' and p == 'N' for g, p, _ in rows)
    fp = sum(g == 'H' and p == 'N' for g, p, _ in rows); fn = sum(g == 'N' and p == 'H' for g, p, _ in rows)
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    res[name] = dict(n=len(rows), dung=ok, acc=round(ok / len(rows), 3), TP=tp, FP=fp, FN=fn, P=round(P, 3), R=round(R, 3), F1=round(2 * P * R / (P + R), 3))
    print(name, res[name], flush=True)
json.dump(res, open('eval/final.json', 'w'), indent=1)
