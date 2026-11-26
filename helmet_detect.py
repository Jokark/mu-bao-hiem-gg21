"""CLI: python helmet_detect.py video.mp4 -o ket_qua.mp4 [--layout plain] [--imgsz 960]"""
import argparse, json, os, sys, time
import cv2
from helmet_core import Settings, process_video, detect_image

ap = argparse.ArgumentParser(description="Phát hiện có đội nón bảo hiểm (ảnh hoặc video)")
ap.add_argument("input")
ap.add_argument("-o", "--output")
ap.add_argument("--layout", choices=["tiktok", "plain"], default="tiktok")
ap.add_argument("--imgsz", type=int, default=960)
ap.add_argument("--conf-person", type=float, default=0.25)
ap.add_argument("--conf-helmet", type=float, default=0.20)
ap.add_argument("--riders-only", action="store_true", help="chỉ xét người ngồi trên xe máy")
ap.add_argument("--no-confirm", action="store_true", help="tắt xác nhận chéo mũ (nhanh hơn)")
ap.add_argument("--head", action="store_true", help="dùng mô hình tự huấn luyện (camera đặt trên cao)")
ap.add_argument("--no-hood", action="store_true", help="tắt kiểm tra trùm mũ áo")
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--max-seconds", type=float, default=0)
ap.add_argument("--title", default=None)
a = ap.parse_args()

st = Settings(imgsz=a.imgsz, conf_person=a.conf_person, conf_helmet=a.conf_helmet,
              riders_only=a.riders_only, layout=a.layout, stride=a.stride, max_seconds=a.max_seconds,
              confirm_helmet=not a.no_confirm, head_mode="vote" if a.head else "off", hood_check=not a.no_hood)
if a.title:
    st.title = a.title.replace("\n", "\n")
base, ext = os.path.splitext(a.input)
if ext.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
    out = a.output or base + "_ketqua.jpg"
    img, stats = detect_image(cv2.imread(a.input), st)
    cv2.imwrite(out, img)
else:
    out = a.output or base + "_ketqua.mp4"
    t0 = time.time()
    def prog(p, m):
        sys.stdout.write(f"\r{p:5.1f}%  {m}      "); sys.stdout.flush()
    stats = process_video(a.input, out, st, prog)
    print(f"\nThời gian xử lý: {time.time()-t0:.1f}s")
stats.pop("timeline", None)
print(json.dumps(stats, ensure_ascii=False, indent=1)[:1500])
print("Đã lưu:", out)
