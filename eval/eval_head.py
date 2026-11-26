"""Đo mô hình tự huấn luyện trên bộ nhãn tay (61 người, lấy từ video 1 và 2 – KHÁC nguồn dữ liệu huấn luyện)."""
import sys, json, cv2
sys.path.insert(0, '.')
import helmet_core as hc
items = json.load(open('eval/items.json')); lab = json.load(open('eval/labels.json'))
m = hc.load_model(); out = {}
for name, kw in [('truoc_train', dict(head_mode='off')), ('vote_0.5', dict(head_mode='vote', head_sure=0.5)),
                 ('vote_0.7', dict(head_mode='vote', head_sure=0.7)), ('override', dict(head_mode='override'))]:
    st = hc.Settings(**kw); cache = {}; ok = tp = fp = fn = 0
    for it in items:
        g = lab[str(it['id'])]
        if g == 'X': continue
        k = (it['clip'], it['t'])
        if k not in cache:
            f = cv2.imread(f"eval/frame_{it['clip']}_{it['t']}.png")
            r = m.predict(f, conf=0.1, imgsz=960, verbose=False, **hc._pkw())[0]
            P, Hh, M = hc._split(r, st, f); d, _ = hc.match(P, Hh, M, st, f.shape[1]); hc.zoom_verify(f, d, st); hc.head_refine(f, d, st)
            cache[k] = d
        b = max(cache[k], key=lambda d: hc._box_iou(d.box, it['box'])); p = 'H' if b.helmet else 'N'
        ok += p == g; tp += g == 'N' and p == 'N'; fp += g == 'H' and p == 'N'; fn += g == 'N' and p == 'H'
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    out[name] = {'dung': ok, 'TP': tp, 'FP': fp, 'FN': fn, 'P': round(P, 3), 'R': round(R, 3), 'F1': round(2 * P * R / max(1e-9, P + R), 3)}
    print(name, out[name], flush=True)
json.dump(out, open('results/head_eval.json', 'w'), indent=1)
