"""So xác nhận chéo trên cả khung (frame) và trên ô nhỏ (crop):
1) độ chính xác trên 61 người có nhãn; 2) tỉ lệ kết luận trùng nhau trên nhiều khung KHÔNG nhãn (để chọn tham số mà không dựa vào nhãn)."""
import sys, json, cv2
sys.path.insert(0, '.')
import helmet_core as hc
items = json.load(open('eval/items.json')); lab = json.load(open('eval/labels.json'))
m = hc.load_model()
CFG = {'frame': dict(confirm_mode='frame'), 'crop_p3_224': dict(confirm_mode='crop', confirm_pad=3.0, confirm_imgsz=224),
       'crop_p5_320': dict(confirm_mode='crop', confirm_pad=5.0, confirm_imgsz=320), 'crop_p3_320': dict(confirm_mode='crop', confirm_pad=3.0, confirm_imgsz=320)}
def decide(f, st):
    r = m.predict(f, conf=0.1, imgsz=960, verbose=False, **hc._pkw())[0]
    P, Hh, M = hc._split(r, st, f); d, _ = hc.match(P, Hh, M, st, f.shape[1]); hc.zoom_verify(f, d, st); return d
out = {}
# 1) nhãn
for name, kw in CFG.items():
    st = hc.Settings(**kw); cache = {}; ok = tp = fp = fn = 0
    for it in items:
        g = lab[str(it['id'])]
        if g == 'X': continue
        k = (it['clip'], it['t'])
        if k not in cache: cache[k] = decide(cv2.imread(f"eval/frame_{it['clip']}_{it['t']}.png"), st)
        b = max(cache[k], key=lambda d: hc._box_iou(d.box, it['box'])); p = 'H' if b.helmet else 'N'
        ok += p == g; tp += g == 'N' and p == 'N'; fp += g == 'H' and p == 'N'; fn += g == 'N' and p == 'H'
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    out[name] = {'dung': ok, 'TP': tp, 'FP': fp, 'FN': fn, 'P': round(P, 3), 'R': round(R, 3), 'F1': round(2 * P * R / max(1e-9, P + R), 3)}
# 2) trùng kết luận với 'frame' trên khung không nhãn (mỗi 10 khung của 6 cảnh)
frames = []
for clip in ['scene1_pho_dong', 'scene2_truong_hoc', 'scene3_cap_doi', 'v2_canh1_doan_xe', 'v2_canh2_xe_tai', 'v2_canh3_duong_rong']:
    cap = cv2.VideoCapture(f'test_videos/{clip}.mp4'); i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % 10 == 5: frames.append(f)
        i += 1
ref = [decide(f, hc.Settings(confirm_mode='frame')) for f in frames]
for name, kw in CFG.items():
    if name == 'frame': continue
    st = hc.Settings(**kw); same = tot = 0
    for f, rd in zip(frames, ref):
        for d in decide(f, st):
            b = max(rd, key=lambda x: hc._box_iou(x.box, d.box), default=None)
            if b is None or hc._box_iou(b.box, d.box) < 0.7: continue
            tot += 1; same += b.helmet == d.helmet
    out[name]['trung_voi_frame'] = f'{same}/{tot}'; out[name]['ti_le_trung'] = round(same / max(1, tot), 4)
out['_so_khung_khong_nhan'] = len(frames)
json.dump(out, open('results/confirm_mode.json', 'w'), indent=1)
for k, v in out.items(): print(k, v)
