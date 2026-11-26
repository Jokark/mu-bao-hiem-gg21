"""Đoạn test: lệch 45 s so với các đoạn đã dùng để train (không trùng thời điểm)."""
import json, os, subprocess, sys, urllib.request, re
info = json.loads(subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", "--live-from-start", "-f", "137", "-j",
                                  "https://www.youtube.com/watch?v=G_G8A6JU_LI"], capture_output=True, text=True).stdout)
base = info["fragment_base_url"]
used = sorted(int(f[:-4]) for f in os.listdir("segs"))
os.makedirs("segs_test", exist_ok=True); os.makedirs("frames_test", exist_ok=True)
for sq in used[2::6][:20]:
    t = sq + 9
    out = f"segs_test/{t}.mp4"
    try:
        open(out, "wb").write(urllib.request.urlopen(f"{base}sq/{t}", timeout=60).read())
    except Exception as e:  # noqa: BLE001
        print("lỗi", t, e); continue
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "2", "-i", out, "-frames:v", "1", "-q:v", "2", f"frames_test/t_{t}.jpg"])
print("DONE", len(os.listdir("frames_test")))
