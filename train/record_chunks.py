"""Thu luồng trực tiếp YouTube thành nhiều đoạn ~40 giây (YouTube chỉ trả phần đệm gần nhất mỗi lần lấy URL)."""
import subprocess, sys, time, os
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
for i in range(1, N + 1):
    t0 = time.time()
    url = subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", "-g", "-f", "best[height<=1080]",
                          "https://www.youtube.com/watch?v=G_G8A6JU_LI"], capture_output=True, text=True).stdout.split()[0]
    out = f"chunk_{i:02d}.ts"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-i", url, "-c", "copy", "-f", "mpegts", out])
    last, still = -1, 0
    while p.poll() is None and time.time() - t0 < 70:
        time.sleep(3)
        size = os.path.getsize(out) if os.path.exists(out) else 0
        still = still + 1 if size == last else 0
        last = size
        if still >= 3:      # không còn đoạn mới -> dừng
            break
    if p.poll() is None:
        p.kill()
    print(i, out, last, round(time.time() - t0), flush=True)
    time.sleep(max(0, 65 - (time.time() - t0)))   # đợi luồng có đoạn mới
print("DONE", flush=True)
