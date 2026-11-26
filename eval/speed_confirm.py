import sys, time, json, cv2
sys.path.insert(0, '.')
import helmet_core as hc
cap = cv2.VideoCapture('test_videos/v2_canh1_doan_xe.mp4'); fr = [cap.read()[1] for _ in range(30)]
m = hc.load_model(); hc.confirm_model(); out = {}
for name, st in [('cu', hc.Settings(confirm_helmet=False)), ('moi', hc.Settings())]:
    m.predict(fr[0], imgsz=960, verbose=False); t = time.time()
    for f in fr:
        r = m.predict(f, conf=0.1, imgsz=960, verbose=False)[0]; P, Hh, M = hc._split(r, st, f); d, _ = hc.match(P, Hh, M, st, f.shape[1]); hc.zoom_verify(f, d, st)
    out[name] = round(1000 * (time.time() - t) / len(fr), 1)
print(out); json.dump(out, open('eval/speed_confirm.json', 'w'))
