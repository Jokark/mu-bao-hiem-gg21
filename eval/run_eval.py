import sys, json, cv2, numpy as np, torch, clip
from PIL import Image
sys.path.insert(0, '.')
import helmet_core as hc
items = json.load(open('eval/items.json')); lab = json.load(open('eval/labels.json'))
st = hc.Settings(confirm_helmet=False); m = hc.load_model()
model, pre = clip.load('ViT-B/32', device='cpu', download_root='weights/clip')
PROMPTS = {
 'H': ['a photo of a person wearing a motorcycle helmet', 'a motorbike rider wearing a helmet, seen from behind',
       'a person with a hard helmet on the head', 'a person wearing a half-face scooter helmet'],
 'N': ['a photo of a person with bare head and visible hair', 'the back of a person head with black hair, no helmet',
       'a student riding a motorbike without a helmet', 'a person with no hat and short hair']}
with torch.no_grad():
    tf = model.encode_text(clip.tokenize(PROMPTS['H'] + PROMPTS['N'])); tf /= tf.norm(dim=-1, keepdim=True)
def clip_p(crop):
    with torch.no_grad():
        f = model.encode_image(pre(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).unsqueeze(0)); f /= f.norm(dim=-1, keepdim=True)
        p = (100 * f @ tf.T).softmax(-1)[0]
    return float(p[:4].sum())
def head_crop(f, box):
    H, W = f.shape[:2]; x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1
    s = max(w * 0.75, h * 0.32)
    cx = (x1 + x2) / 2
    a, b = int(max(0, cx - s / 2)), int(max(0, y1 - 0.06 * h)); c, d = int(min(W, cx + s / 2)), int(min(H, y1 - 0.06 * h + s))
    return f[b:d, a:c]
rows = []
for it in items:
    if lab[str(it['id'])] == 'X': continue
    f = cv2.imread(f"eval/frame_{it['clip']}_{it['t']}.png")
    r = m.predict(f, conf=0.1, imgsz=960, verbose=False)[0]
    P, Hh, M = hc._split(r, st, f)
    dets, _ = hc.match(P, Hh, M, st, f.shape[1])
    d = min(dets, key=lambda d: sum(abs(a - b) for a, b in zip(d.box, it['box'])))
    det_match = d.helmet
    hc.zoom_verify(f, [d], st)
    rows.append({'id': it['id'], 'gt': lab[str(it['id'])], 'match': det_match, 'zoom': d.helmet,
                 'clip': round(clip_p(head_crop(f, it['box'])), 3), 'h': it['box'][3] - it['box'][1]})
json.dump(rows, open('eval/scores.json', 'w'), indent=0)
def report(name, pred):
    tp = sum(1 for r in rows if r['gt'] == 'N' and pred(r) == 'N'); fp = sum(1 for r in rows if r['gt'] == 'H' and pred(r) == 'N')
    fn = sum(1 for r in rows if r['gt'] == 'N' and pred(r) == 'H'); acc = sum(pred(r) == r['gt'] for r in rows) / len(rows)
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn); F = 2 * P * R / max(1e-9, P + R)
    print(f"{name:28s} acc={acc:.3f}  'khong mu': P={P:.3f} R={R:.3f} F1={F:.3f}  (TP={tp} FP={fp} FN={fn})")
print('n =', len(rows), 'H', sum(r['gt'] == 'H' for r in rows), 'N', sum(r['gt'] == 'N' for r in rows))
report('chi ghep mu (khong phong to)', lambda r: 'H' if r['match'] else 'N')
report('hien tai (ghep + phong to)', lambda r: 'H' if r['zoom'] else 'N')
report('chi CLIP (p>=0.5)', lambda r: 'H' if r['clip'] >= .5 else 'N')
for lo, hi in [(0.3, 0.7), (0.25, 0.75), (0.2, 0.8)]:
    report(f'ket hop lo={lo} hi={hi}', lambda r, lo=lo, hi=hi: ('N' if r['clip'] < lo else 'H') if r['zoom'] else ('H' if r['clip'] >= hi else 'N'))
for r in rows:
    print(r['id'], r['gt'], int(r['match']), int(r['zoom']), r['clip'], end=' | ')
