import sys, json, cv2, numpy as np
sys.path.insert(0, '.')
import helmet_core as hc
st = hc.Settings(confirm_helmet=False)
m = hc.load_model()
clips = [('v2_canh1_doan_xe', [1, 3.5, 6]), ('v2_canh2_xe_tai', [1, 3.5, 6]), ('v2_canh3_duong_rong', [1, 3.5, 6]),
         ('scene1_pho_dong', [1.5, 4.5]), ('scene2_truong_hoc', [1.5, 4.5]), ('scene3_cap_doi', [1.5, 5])]
items, tiles = [], []
for clip, ts in clips:
    cap = cv2.VideoCapture(f'test_videos/{clip}.mp4')
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, f = cap.read()
        H, W = f.shape[:2]
        cv2.imwrite(f'eval/frame_{clip}_{t}.png', f)
        r = m.predict(f, conf=0.1, imgsz=960, verbose=False)[0]
        P, Hh, M = hc._split(r, st, f)
        for box, conf, _ in P:
            x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1
            if h < 0.15 * H or (x1 <= 2 or x2 >= W - 2) and w < 0.35 * h: continue
            cx1, cy1 = int(max(0, x1 - .1 * w)), int(max(0, y1 - .08 * h)); cx2, cy2 = int(min(W, x2 + .1 * w)), int(min(H, y1 + .45 * h))
            c = f[cy1:cy2, cx1:cx2]
            s = 150 / max(c.shape[:2]); c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            tile = np.full((175, 150, 3), 255, np.uint8); tile[:c.shape[0], :c.shape[1]] = c
            cv2.putText(tile, str(len(items)), (4, 170), 0, 0.6, (0, 0, 255), 2)
            tiles.append(tile); items.append({'id': len(items), 'clip': clip, 't': t, 'box': [round(v, 1) for v in box], 'conf': round(conf, 3)})
json.dump(items, open('eval/items.json', 'w'), indent=0)
for k in range(0, len(tiles), 40):
    chunk = tiles[k:k + 40] + [np.full((175, 150, 3), 255, np.uint8)] * (-len(tiles[k:k + 40]) % 10)
    rows = [np.hstack(chunk[i:i + 10]) for i in range(0, len(chunk), 10)]
    cv2.imwrite(f'eval/sheet_{k // 40}.jpg', np.vstack(rows))
print(len(items))
