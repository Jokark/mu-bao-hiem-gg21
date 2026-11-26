"""Chạy pipeline đầy đủ trên các video, lưu thống kê JSON vào results/."""
import sys, json, time
sys.path.insert(0, '.')
import helmet_core as hc
for name in sys.argv[1:]:
    st = hc.Settings(layout='plain'); t = time.time()
    s = hc.process_video(f'test_videos/{name}.mp4', f'outputs/res_{name}.mp4', st)
    s['giay_xu_ly'] = round(time.time() - t, 1)
    json.dump(s, open(f'results/{name}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(name, s['tong_nguoi'], s['co_non'], s['khong_non'], s['so_khung'], s['giay_xu_ly'], flush=True)
