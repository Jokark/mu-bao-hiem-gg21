"""Web test cho tool phát hiện nón bảo hiểm.

Chạy:  python server.py     ->  mở http://127.0.0.1:8765
"""
import base64
import os
import queue
import re
import threading
import time
import traceback
import uuid
from dataclasses import fields

import cv2
import numpy as np
from flask import Flask, abort, jsonify, request, send_from_directory

import helmet_core as hc

ROOT = os.path.dirname(os.path.abspath(__file__))
DIRS = {
    "test_videos": os.path.join(ROOT, "test_videos"),
    "uploads": os.path.join(ROOT, "uploads"),
    "outputs": os.path.join(ROOT, "outputs"),
}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1 GB

jobs: dict[str, dict] = {}
job_q: "queue.Queue[str]" = queue.Queue()


def safe_name(name: str) -> str:
    base, ext = os.path.splitext(os.path.basename(name or "video"))
    base = re.sub(r"[^\w\-]+", "_", base, flags=re.UNICODE).strip("_")[:60] or "video"
    return base + ext.lower()


def settings_from_form(form) -> hc.Settings:
    st = hc.Settings()
    for f in fields(hc.Settings):
        if f.name not in form:
            continue
        v = form.get(f.name)
        cur = getattr(st, f.name)
        try:
            if isinstance(cur, bool):
                v = str(v).lower() in ("1", "true", "on", "yes")
            elif isinstance(cur, int):
                v = int(float(v))
            elif isinstance(cur, float):
                v = float(v)
            else:
                v = str(v).replace("\\n", "\n")
        except ValueError:
            continue
        setattr(st, f.name, v)
    st.imgsz = max(320, min(1600, st.imgsz // 32 * 32))
    st.stride = max(1, min(10, st.stride))
    if st.layout not in ("tiktok", "plain"):
        st.layout = "tiktok"
    return st


def resolve_input(form, files):
    """Trả về (đường_dẫn, url_xem) của video đầu vào: file tải lên hoặc video mẫu."""
    up = files.get("file")
    if up and up.filename:
        name = f"{uuid.uuid4().hex[:8]}_{safe_name(up.filename)}"
        path = os.path.join(DIRS["uploads"], name)
        up.save(path)
        return path, f"/files/uploads/{name}"
    sample = os.path.basename(form.get("sample", ""))
    path = os.path.join(DIRS["test_videos"], sample)
    if sample and os.path.isfile(path):
        return path, f"/files/test_videos/{sample}"
    abort(400, "Chưa chọn video")


# ------------------------------------------------------------------ worker
def worker():
    while True:
        jid = job_q.get()
        job = jobs.get(jid)
        if not job or job["status"] == "cancelled":
            continue
        job["status"] = "running"
        job["started"] = time.time()

        def prog(p, msg, job=job):
            job["progress"] = round(p, 1)
            job["message"] = msg

        try:
            stats = hc.process_video(job["input_path"], job["output_path"], job["settings_obj"], prog,
                                     cancel=lambda job=job: job.get("cancel", False))
            job["stats"] = stats
            job["status"] = "done"
            job["output_url"] = "/files/outputs/" + os.path.basename(job["output_path"])
        except Exception as e:  # noqa: BLE001
            job["status"] = "cancelled" if job.get("cancel") else "error"
            job["error"] = str(e)
            traceback.print_exc()
        job["finished"] = time.time()


threading.Thread(target=worker, daemon=True).start()


def public(job):
    return {k: v for k, v in job.items() if k not in ("settings_obj", "input_path", "output_path")}


# ------------------------------------------------------------------ routes
@app.get("/")
def index():
    return send_from_directory(os.path.join(ROOT, "web"), "index.html")


@app.get("/files/<kind>/<path:name>")
def files(kind, name):
    if kind not in DIRS:
        abort(404)
    return send_from_directory(DIRS[kind], name, conditional=True)


@app.get("/api/samples")
def samples():
    out = []
    for f in sorted(os.listdir(DIRS["test_videos"])):
        if not f.lower().endswith(VIDEO_EXT):
            continue
        cap = cv2.VideoCapture(os.path.join(DIRS["test_videos"], f))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        out.append({"name": f, "url": f"/files/test_videos/{f}", "duration": round(n / fps, 1),
                    "size": f"{w}x{h}", "reference": f.startswith("mau_")})
    return jsonify(out)


@app.post("/api/jobs")
def create_job():
    st = settings_from_form(request.form)
    path, url = resolve_input(request.form, request.files)
    jid = uuid.uuid4().hex[:10]
    base = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(DIRS["outputs"], f"{base}_{st.layout}_{jid}.mp4")
    jobs[jid] = {
        "id": jid, "status": "queued", "progress": 0, "message": "Đang chờ…",
        "input_name": os.path.basename(path), "input_url": url, "created": time.time(),
        "settings": {f.name: getattr(st, f.name) for f in fields(st)},
        "settings_obj": st, "input_path": path, "output_path": out,
    }
    job_q.put(jid)
    return jsonify(public(jobs[jid]))


@app.get("/api/jobs")
def list_jobs():
    return jsonify([public(j) for j in sorted(jobs.values(), key=lambda j: -j["created"])][:30])


@app.get("/api/jobs/<jid>")
def get_job(jid):
    if jid not in jobs:
        abort(404)
    return jsonify(public(jobs[jid]))


@app.post("/api/jobs/<jid>/cancel")
def cancel_job(jid):
    job = jobs.get(jid) or abort(404)
    job["cancel"] = True
    if job["status"] == "queued":
        job["status"] = "cancelled"
    return jsonify(public(job))


def _img_response(img, stats):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return jsonify({"image": "data:image/jpeg;base64," + base64.b64encode(buf).decode(), "stats": stats})


@app.post("/api/image")
def detect_image():
    """Ảnh tải lên, hoặc 1 khung hình của video (sample/url + t giây)."""
    st = settings_from_form(request.form)
    up = request.files.get("file")
    if up and up.filename and up.filename.lower().endswith(IMAGE_EXT):
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
    else:
        src = request.form.get("src", "")  # dạng /files/<kind>/<name>
        m = re.match(r"^/files/(test_videos|uploads)/([^/]+)$", src)
        if not m:
            abort(400, "Thiếu ảnh hoặc video")
        path = os.path.join(DIRS[m.group(1)], os.path.basename(m.group(2)))
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_MSEC, float(request.form.get("t", 0)) * 1000)
        ok, img = cap.read()
        cap.release()
        if not ok:
            abort(400, "Không đọc được khung hình")
    if img is None:
        abort(400, "Ảnh không hợp lệ")
    t0 = time.time()
    out, stats = hc.detect_image(img, st)
    stats["ms"] = int((time.time() - t0) * 1000)
    return _img_response(out, stats)


@app.errorhandler(400)
def bad(e):
    return jsonify({"error": e.description}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8765))
    print(f"Đang nạp model…")
    hc.load_model()
    print(f"Web test: http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, threaded=True, debug=False)
