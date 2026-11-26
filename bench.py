import sys, time, json, cv2
sys.path.insert(0, '.')
import helmet_core as hc
res = {}
# 1) toc do theo imgsz (30 khung, scene2)
m = hc._new_model()
cap = cv2.VideoCapture('test_videos/scene2_truong_hoc.mp4'); frames = [cap.read()[1] for _ in range(30)]
for sz in (640, 960, 1280):
    m.predict(frames[0], imgsz=sz, verbose=False)
    t = time.time()
    for f in frames: m.predict(f, conf=0.1, imgsz=sz, verbose=False)
    res[f'ms_{sz}'] = round(1000 * (time.time() - t) / len(frames), 1)
# 2) doi chung tren scene3 (ground truth: tat ca deu doi mu)
for name, kw in [('baseline', dict(zoom_check=False, judge_ratio=0.0)), ('day_du', {})]:
    st = hc.Settings(layout='plain', **kw); t = time.time()
    s = hc.process_video('test_videos/scene3_cap_doi.mp4', f'outputs/bench_{name}.mp4', st)
    res[name] = {k: s[k] for k in ('tong_nguoi', 'co_non', 'khong_non', 'so_khung')} | {'giay': round(time.time() - t, 1)}
json.dump(res, open('bench.json', 'w'), indent=1); print(res)
