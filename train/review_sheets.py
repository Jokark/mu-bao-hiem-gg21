"""Tạo ảnh rà nhãn theo lớp: toàn bộ 'không mũ' + mẫu ngẫu nhiên 'có mũ' (seed cố định)."""
import json, os, random, cv2, numpy as np, sys
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = sys.argv[1]
recs = json.load(open(os.path.join(HERE, 'pseudo.json')))
no = [r for r in recs if r['cls'] == 1]
random.seed(0); yes = random.sample([r for r in recs if r['cls'] == 0], 120)
out = os.path.join(HERE, 'review_cls'); os.makedirs(out, exist_ok=True)
def tile(r):
    f = cv2.imread(os.path.join(SRC, r['file'] + '.jpg')); H, W = f.shape[:2]
    x1, y1, x2, y2 = r['box']; s = max(x2 - x1, y2 - y1) * 1.8; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 + 0.3 * s
    c = f[int(max(0, cy - s)):int(min(H, cy + s)), int(max(0, cx - s)):int(min(W, cx + s))]
    c = cv2.resize(c, (130, 130), interpolation=cv2.INTER_CUBIC)
    t = np.full((150, 130, 3), 255, np.uint8); t[:130] = c
    cv2.putText(t, str(r['id']), (3, 146), 0, 0.5, (0, 0, 0), 1); return t
for name, lst in [('khong_mu', no), ('co_mu_mau', yes)]:
    for i in range(0, len(lst), 50):
        ch = [tile(r) for r in lst[i:i + 50]]; ch += [np.full((150, 130, 3), 255, np.uint8)] * (-len(ch) % 10)
        cv2.imwrite(os.path.join(out, f'{name}_{i // 50}.jpg'), np.vstack([np.hstack(ch[j:j + 10]) for j in range(0, len(ch), 10)]))
json.dump([r['id'] for r in yes], open(os.path.join(HERE, 'sample_yes_ids.json'), 'w'))
print(len(no), len(yes))
