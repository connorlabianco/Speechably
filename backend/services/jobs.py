"""
Background analysis jobs.

A 5-minute talk takes a minute or more on a CPU Space. That is too long to
hold one HTTP request open behind Hugging Face's proxy. So /api/upload
returns a job id right away, and the browser polls /api/jobs/<id>.
Jobs run one at a time by default (JOB_WORKERS=1), which keeps peak RAM
predictable on the free CPU tier.
"""
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Optional

_executor = ThreadPoolExecutor(max_workers=int(os.environ.get("JOB_WORKERS", "1")))
_jobs: Dict[str, Dict] = {}
_lock = threading.Lock()
TTL = 3600


def _gc():
    now = time.time()
    with _lock:
        for jid in [j for j, v in _jobs.items() if now - v["updated"] > TTL]:
            _jobs.pop(jid, None)


def submit(user_id: int, fn: Callable[[Callable[[str, float], None]], Dict]) -> str:
    _gc()
    jid = uuid.uuid4().hex
    with _lock:
        queued = sum(1 for j in _jobs.values() if j["state"] in ("queued", "running"))
        _jobs[jid] = {"id": jid, "user_id": user_id, "state": "queued", "message": "Queued",
                      "progress": 0.0, "result": None, "error": None, "status": 200,
                      "queue_position": queued, "updated": time.time()}

    def progress(msg: str, frac: float):
        with _lock:
            j = _jobs.get(jid)
            if j:
                j.update(state="running", message=msg, progress=round(frac, 3), updated=time.time())

    def run():
        progress("Starting", 0.01)
        try:
            result = fn(progress)
            with _lock:
                _jobs[jid].update(state="done", result=result, progress=1.0, message="Done",
                                  updated=time.time())
        except Exception as e:  # noqa: BLE001
            status = getattr(e, "status", 500)
            msg = str(e) if status < 500 or getattr(e, "code", None) else "Analysis failed."
            with _lock:
                _jobs[jid].update(state="error", error=msg, status=status, updated=time.time())
            if status >= 500:
                import traceback
                traceback.print_exc()

    _executor.submit(run)
    return jid


def get(jid: str, user_id: int) -> Optional[Dict]:
    with _lock:
        j = _jobs.get(jid)
        if not j or j["user_id"] != user_id:
            return None
        return {k: v for k, v in j.items() if k not in ("user_id",)}


def active_count(user_id: int) -> int:
    with _lock:
        return sum(1 for j in _jobs.values()
                   if j["user_id"] == user_id and j["state"] in ("queued", "running"))
