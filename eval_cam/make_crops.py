"""Bộ test camera trực tiếp: cắt vùng đầu mọi người (cao >= 12% khung) trong 20 khung không dùng để train."""
import sys, json, glob, os, cv2, numpy as np
sys.path.insert(0, '.')
import helmet_core as hc
st = hc.Settings(imgsz=1280, confirm_helmet=False); m = hc.load_model()
items, tiles = [], []
for fp in sorted(glob.glob('../yt_data/frames_test/*.jpg')):
    f = cv2.imread(fp); H, W = f.shape[:2]; name = os.path.basename(fp)
    cv2.imwrite(f'eval_cam/{name}', f)
    r = m.predict(f, conf=0.1, imgsz=1280, verbose=False, **hc._pkw())[0]
    P, _, _ = hc._split(r, st, f)
    for box, conf, _ in P:
        x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1
        if h < 0.12 * H: continue
        c = f[int(max(0, y1 - .08 * h)):int(min(H, y1 + .5 * h)), int(max(0, x1 - .15 * w)):int(min(W, x2 + .15 * w))]
        s = 150 / max(c.shape[:2]); c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        t = np.full((175, 150, 3), 255, np.uint8); t[:c.shape[0], :c.shape[1]] = c
        cv2.putText(t, str(len(items)), (4, 170), 0, 0.6, (0, 0, 255), 2); tiles.append(t)
        items.append({'id': len(items), 'file': name, 'box': [round(v, 1) for v in box]})
json.dump(items, open('eval_cam/items.json', 'w'), indent=0)
for k in range(0, len(tiles), 40):
    ch = tiles[k:k + 40]; ch += [np.full((175, 150, 3), 255, np.uint8)] * (-len(ch) % 10)
    cv2.imwrite(f'eval_cam/sheet_{k // 40}.jpg', np.vstack([np.hstack(ch[i:i + 10]) for i in range(0, len(ch), 10)]))
print(len(items))
