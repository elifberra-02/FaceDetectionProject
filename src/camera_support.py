"""Launch the camera detector without importing its model into the UI."""
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def start_camera(camera, detector, condition, parameters):
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    script = ROOT / "src" / "camera_worker.py"
    if not python.is_file() or not script.is_file():
        raise OSError("The camera program or project Python environment could not be found.")
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    return subprocess.Popen(
        [str(python), "-u", "-B", str(script), "--camera", str(camera),
         "--detector", detector, "--condition", condition,
         "--alpha", str(parameters["alpha"]), "--beta", str(parameters["beta"]),
         "--clahe-clip", str(parameters["clahe_clip"])],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=environment, **options,
    )


def request_camera_stop(process):
    """Request a graceful release; the caller provides a timed kill fallback."""
    if process is None or process.poll() is not None:
        return
    try:
        process.stdin.write(json.dumps({"command": "stop"}) + "\n")
        process.stdin.flush()
    except (OSError, ValueError, AttributeError):
        pass


def stop_when_requested(process, cancelled, grace=2.0):
    """Watch cancellation even when the camera is still opening its device."""
    while process.poll() is None:
        if not cancelled.wait(0.05):
            continue
        request_camera_stop(process)
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=grace)
        return
