"""Đo tốc độ đầu-cuối (process_video, khung 9:16) cho code cũ / mới trên thiết bị hiện tại.
Chạy:  python eval/eval_speed.py <tên_cấu_hình> <old|new> [imgsz]
Đặt CUDA_VISIBLE_DEVICES= để ép chạy CPU."""
import sys, json, time, os
sys.path.insert(0, '.')
name, ver = sys.argv[1], sys.argv[2]
imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 960
hc = __import__('helmet_core_old' if ver == 'old' else 'helmet_core')
clip = 'v2_canh1_doan_xe'
st = hc.Settings(layout='tiktok', imgsz=imgsz, **({'recheck_every': int(os.environ['RECHECK'])} if os.environ.get('RECHECK') else {}))
hc.process_video(f'test_videos/{clip}.mp4', 'outputs/_warm.mp4', hc.Settings(layout='plain', max_seconds=0.5, imgsz=imgsz))  # khởi động
t = time.perf_counter()
s = hc.process_video(f'test_videos/{clip}.mp4', f'outputs/speed_{name}.mp4', st)
total = time.perf_counter() - t
import torch
r = {'cau_hinh': name, 'code': ver, 'imgsz': imgsz, 'cuda': torch.cuda.is_available() and torch.cuda.device_count() > 0, 'so_khung': s['so_khung'],
     'giay_tong': round(total, 2), 'ms_khung_tong': round(1000 * total / s['so_khung'], 1), 'fps_tong': round(s['so_khung'] / total, 1),
     'toc_do': s.get('toc_do'), 'tong_nguoi': s['tong_nguoi'], 'co_mu': s['co_non'], 'khong_mu': s['khong_non']}
os.makedirs('results/speed', exist_ok=True)
json.dump(r, open(f'results/speed/{name}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(r, ensure_ascii=False))
