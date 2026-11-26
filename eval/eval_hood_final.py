"""Đo trạng thái 'chưa rõ (trùm mũ áo)' trên 2 bộ test: video 1+2 và camera trực tiếp.
Nhãn: H có mũ, N không mũ, T trùm mũ áo (che kín đầu). 'Vi phạm' = kết luận 'khong'."""
import sys, json, cv2
sys.path.insert(0, '.')
import helmet_core as hc
SETS = {
    'video12': ('eval/items.json', 'eval/labels.json', [4, 9], lambda it: f"eval/frame_{it['clip']}_{it['t']}.png", 960),
    'camera': ('eval_cam/items.json', 'eval_cam/labels.json', [27, 46, 69, 118, 122, 128, 141, 147], lambda it: f"eval_cam/{it['file']}", 1280),
}
m = hc.load_model(); out = {}
for sname, (ip, lp, hood_ids, path, imgsz) in SETS.items():
    items = json.load(open(ip)); lab = json.load(open(lp))
    for name, kw in [('khong_tach', dict(hood_check=False)), ('tach_trum_mu_ao', dict(hood_check=True))]:
        st = hc.Settings(imgsz=imgsz, **kw); cache = {}; cnt = {k: {'mu': 0, 'khong': 0, 'chua_ro': 0} for k in 'HNT'}
        for it in items:
            g = 'T' if it['id'] in hood_ids else lab[str(it['id'])]
            if g == 'X': continue
            f_ = path(it)
            if f_ not in cache:
                f = cv2.imread(f_); r = m.predict(f, conf=0.1, imgsz=imgsz, verbose=False, **hc._pkw())[0]
                P, Hh, M = hc._split(r, st, f); d, _ = hc.match(P, Hh, M, st, f.shape[1]); hc.zoom_verify(f, d, st); hc.hood_check(f, d, st)
                cache[f_] = d
            b = max(cache[f_], key=lambda d: hc._box_iou(d.box, it['box']))
            cnt[g]['mu' if b.helmet else 'chua_ro' if b.hood else 'khong'] += 1
        n_N = sum(cnt['N'].values())
        res = {'dem': cnt,
               'bat_dung_khong_mu': f"{cnt['N']['khong']}/{n_N}",
               'bao_nham_vi_pham_nguoi_co_mu': cnt['H']['khong'],
               'bao_nham_vi_pham_nguoi_trum_mu_ao': f"{cnt['T']['khong']}/{sum(cnt['T'].values())}"}
        tp = cnt['N']['khong']; fp = cnt['H']['khong'] + cnt['T']['khong']; fn = n_N - tp
        P = tp / max(1, tp + fp); R = tp / max(1, n_N)
        res.update(P=round(P, 3), R=round(R, 3), F1=round(2 * P * R / max(1e-9, P + R), 3))
        out[f'{sname}/{name}'] = res
        print(sname, name, {k: res[k] for k in ['bat_dung_khong_mu', 'bao_nham_vi_pham_nguoi_co_mu', 'bao_nham_vi_pham_nguoi_trum_mu_ao', 'P', 'R', 'F1']}, flush=True)
json.dump(out, open('results/hood_eval.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
