import sys, json, cv2, numpy as np, torch, clip
from PIL import Image
sys.path.insert(0, '.')
import helmet_core as hc
items = json.load(open('eval/items.json')); lab = json.load(open('eval/labels.json'))
st = hc.Settings(confirm_helmet=False); m = hc.load_model()
model, pre = clip.load('ViT-B/32', device='cpu', download_root='weights/clip')
H_P = ['a motorcycle helmet', 'a hard plastic helmet on a head', 'the back of a motorbike helmet', 'a helmet with a smooth shiny shell']
N_P = ['black hair on the back of a head', 'the back of a head with short black hair', 'a hair bun', 'a human head with hair, no helmet']
with torch.no_grad():
    tf = model.encode_text(clip.tokenize(H_P + N_P)); tf /= tf.norm(dim=-1, keepdim=True)
def cp(c):
    with torch.no_grad():
        f = model.encode_image(pre(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))).unsqueeze(0)); f /= f.norm(dim=-1, keepdim=True)
        return float((100 * f @ tf.T).softmax(-1)[0][:4].sum())
rows = []
for it in items:
    g = lab[str(it['id'])]
    if g == 'X': continue
    f = cv2.imread(f"eval/frame_{it['clip']}_{it['t']}.png"); Hf, Wf = f.shape[:2]
    r = m.predict(f, conf=0.1, imgsz=960, verbose=False)[0]
    P, Hh, M = hc._split(r, st, f); dets, _ = hc.match(P, Hh, M, st, Wf)
    d = min(dets, key=lambda d: sum(abs(a - b) for a, b in zip(d.box, it['box'])))
    if not d.helmet: continue
    hconf = max((h[1] for h in Hh if h[0] == d.head), default=0)
    x1, y1, x2, y2 = d.head; w, h = x2 - x1, y2 - y1; p = 0.35
    c = f[int(max(0, y1 - p * h)):int(min(Hf, y2 + p * h)), int(max(0, x1 - p * w)):int(min(Wf, x2 + p * w))]
    rows.append((it['id'], g, round(hconf, 2), round(cp(c), 3), int(w)))
for r in sorted(rows, key=lambda r: r[3]): print(r)
