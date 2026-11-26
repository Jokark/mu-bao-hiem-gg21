"""Đối chứng trên cảnh 3 (mọi người đều đội mũ): tắt dần từng cải tiến."""
import sys, json, time
sys.path.insert(0, '.')
import helmet_core as hc
res = {}
for name, kw in [('doi_chung', dict(zoom_check=False, judge_ratio=0.0, confirm_helmet=False)),
                 ('khong_xac_nhan', dict(confirm_helmet=False)), ('day_du', {})]:
    st = hc.Settings(layout='plain', **kw); t = time.time()
    s = hc.process_video('test_videos/scene3_cap_doi.mp4', f'outputs/bench_{name}.mp4', st)
    res[name] = {k: s[k] for k in ('tong_nguoi', 'co_non', 'khong_non', 'so_khung')} | {'giay': round(time.time() - t, 1)}
    print(name, res[name], flush=True)
json.dump(res, open('results/bench2.json', 'w'), indent=1)
