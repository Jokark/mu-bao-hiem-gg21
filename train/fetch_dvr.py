"""Lấy khung hình ban ngày từ vùng tua lại (DVR 4 giờ) của luồng trực tiếp: mỗi 90 giây tải 1 đoạn 5 giây (1080p)."""
import json, os, subprocess, sys, urllib.request, re
info = json.loads(subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", "--live-from-start", "-f", "137", "-j",
                                  "https://www.youtube.com/watch?v=G_G8A6JU_LI"], capture_output=True, text=True).stdout)
base = info["fragment_base_url"]
mpd = urllib.request.urlopen(info["url"], timeout=30).read().decode()
first = int(re.search(r'startNumber="(\d+)"', mpd).group(1))
last = max(int(x) for x in re.findall(r'sq/(\d+)', mpd))
stop = int(sys.argv[1]) if len(sys.argv) > 1 else last     # số thứ tự đoạn cuối cần lấy
os.makedirs("segs", exist_ok=True); os.makedirs("frames_day", exist_ok=True)
n = 0
for sq in range(first + 6, stop, 18):        # 18 đoạn x 5 s = 90 s
    out = f"segs/{sq}.mp4"
    if not os.path.exists(out):
        try:
            open(out, "wb").write(urllib.request.urlopen(f"{base}sq/{sq}", timeout=60).read())
        except Exception as e:  # noqa: BLE001
            print("lỗi", sq, e, flush=True); continue
    for k, t in enumerate((0.5, 3.5)):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", out, "-frames:v", "1", "-q:v", "2",
                        f"frames_day/d_{sq}_{k}.jpg"])
    n += 1
    print(n, sq, flush=True)
print("DONE first", first, "last", last, flush=True)
