"""Áp dụng sửa nhãn tay: đổi lớp / bỏ nhãn (bỏ = tô xám vùng đầu trong ảnh để mô hình không học nhầm)."""
import json, os, cv2
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'dataset')
recs = json.load(open(os.path.join(HERE, 'pseudo.json'))); cor = json.load(open(os.path.join(HERE, 'corrections.json')))
to_mu, to_no, drop = set(cor['to_mu']), set(cor['to_khong_mu']), set(cor['drop'])
by_file = defaultdict(list)
for r in recs: by_file[(r['split'], r['file'])].append(r)
stat = defaultdict(int)
for (split, name), lst in by_file.items():
    ip = os.path.join(D, 'images', split, name + '.jpg'); img = cv2.imread(ip); H, W = img.shape[:2]; lines = []
    for r in lst:
        x1, y1, x2, y2 = r['box']
        if r['id'] in drop:
            s = max(x2 - x1, y2 - y1)
            img[int(max(0, y1 - .4 * s)):int(min(H, y2 + .4 * s)), int(max(0, x1 - .4 * s)):int(min(W, x2 + .4 * s))] = 114
            stat['bo'] += 1; continue
        c = 0 if r['id'] in to_mu else 1 if r['id'] in to_no else r['cls']
        stat['doi'] += c != r['cls']; stat[f'lop{c}'] += 1
        lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    cv2.imwrite(ip, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    open(os.path.join(D, 'labels', split, name + '.txt'), 'w').write('\n'.join(lines) + ('\n' if lines else ''))
print(dict(stat))
