"""Background jobs for the dashboard: one heavy job at a time, state on disk, resumable.

A job (scene images, audio mix, final render) runs in a thread on the server, so closing the
phone's browser or losing the connection does not stop it: the page asks for the project's job
again and picks the progress up. The state is written to ``<project>/web/job.json``; a job that
was running when the server stopped is reported as ``interrupted`` and can be started again,
continuing from the engines' checkpoints (finished scenes and video segments are reused).
"""

from __future__ import annotations

import collections
import logging
import re
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Callable

from docuforge.core.fsutil import atomic_write_json, read_json

log = logging.getLogger(__name__)

JOB_FILE = "web/job.json"

# (pattern, stage label, progress) for the audio engine, then the video engine (render = both).
AUDIO_STAGES = [
    (re.compile(r"audio engine \|"), "بدء محرك الصوت", 2),
    (re.compile(r"synthesising|checkpoint hit|TTS:"), "تحويل النص إلى صوت", 8),
    (re.compile(r"voiceover|Whisper|whisper"), "تحليل التعليق الصوتي ومطابقته", 10),
    (re.compile(r"Narration track"), "تجميع التعليق بالتوقيت الدقيق", 14),
    (re.compile(r"word timings"), "مطابقة توقيت الكلمات", 18),
    (re.compile(r"Music '|Sound design:"), "تصميم الصوت السينمائي", 22),
    (re.compile(r"Mixing \("), "المكساج", 26),
    (re.compile(r"Mastered"), "الماسترينج والليمتر", 32),
    (re.compile(r"QA "), "فحص جودة الصوت", 36),
]
VIDEO_STAGES = [
    (re.compile(r"video engine \|"), "بدء محرك الفيديو", 41),
    (re.compile(r"Timeline:"), "بناء الخط الزمني", 43),
    (re.compile(r"visual:"), "تجهيز الصور واللقطات", 47),
    (re.compile(r"rendering \d+/\d+ scene segment"), "ريندر المشاهد", 55),
    (re.compile(r"frames encoded"), "ريندر المشاهد", 55),
    (re.compile(r"preview|Assembl|assembl"), "التجميع النهائي", 92),
    (re.compile(r"QA \w+ "), "فحص جودة الفيديو", 96),
]
_ENCODED = re.compile(r"\[(\w+)\] scene \S+: \d+ frames encoded")
_RENDERING = re.compile(r"\[(\w+)\] rendering (\d+)/(\d+) scene segment")


class Job:
    def __init__(self, project_dir: Path, kind: str, label: str):
        self.id = uuid.uuid4().hex[:12]
        self.project_dir = Path(project_dir)
        self.kind = kind
        self.label = label
        self.status = "queued"
        self.stage = "في الانتظار"
        self.progress = 0.0
        self.log: collections.deque[str] = collections.deque(maxlen=80)
        self.started = time.time()
        self.finished: float | None = None
        self.error = ""
        self.result: dict = {}
        self._saved = 0.0
        self._segments = {"todo": 0, "done": 0}

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "label": self.label, "status": self.status, "stage": self.stage,
                "progress": round(self.progress, 1), "log": list(self.log)[-25:], "started": self.started,
                "finished": self.finished, "error": self.error, "result": self.result,
                "elapsed": round((self.finished or time.time()) - self.started, 1)}

    def update(self, *, stage: str | None = None, progress: float | None = None, force: bool = False) -> None:
        if stage:
            self.stage = stage
        if progress is not None:
            self.progress = max(self.progress, min(100.0, progress))
        if force or time.time() - self._saved > 0.7:
            self.save()

    def save(self) -> None:
        self._saved = time.time()
        try:
            atomic_write_json(self.project_dir / JOB_FILE, self.to_dict())
        except OSError as exc:
            log.debug("job state not saved: %s", exc)

    # progress from the engines' log lines
    def feed(self, message: str) -> None:
        self.log.append(message[:300])
        stages = AUDIO_STAGES if self.kind == "audio" else AUDIO_STAGES + VIDEO_STAGES
        for pattern, label, value in stages:
            if pattern.search(message):
                if self.kind == "audio":
                    value = min(95.0, value * 2.6)
                self.update(stage=label, progress=value)
                break
        m = _RENDERING.search(message)
        if m:
            self._segments["todo"] += int(m.group(2))
        if _ENCODED.search(message) and self.kind == "render":
            self._segments["done"] += 1
            todo = max(1, self._segments["todo"])
            self.update(stage="ريندر المشاهد", progress=55 + 37 * min(1.0, self._segments["done"] / todo))
        self.update()


class _JobLogHandler(logging.Handler):
    def __init__(self, job: Job):
        super().__init__(logging.INFO)
        self.job = job

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.job.feed(record.getMessage())
        except Exception:   # never let progress reporting break a render
            pass


class JobManager:
    """Runs one job at a time (a phone or a small PC has no room for two renders)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.current: Job | None = None
        self.jobs: dict[str, Job] = {}

    def busy(self) -> Job | None:
        job = self.current
        return job if job and job.status in ("queued", "running") else None

    def start(self, project_dir: Path, kind: str, label: str, work: Callable[[Job], dict]) -> Job:
        with self._lock:
            if self.busy():
                raise RuntimeError(f"another job is running: {self.current.label}")
            job = Job(project_dir, kind, label)
            self.current = job
            self.jobs[job.id] = job
        job.save()
        threading.Thread(target=self._run, args=(job, work), name=f"job-{job.id}", daemon=True).start()
        return job

    def _run(self, job: Job, work: Callable[[Job], dict]) -> None:
        handler = _JobLogHandler(job)
        root = logging.getLogger("docuforge")
        root.addHandler(handler)
        previous = root.level
        if root.level == logging.NOTSET or root.level > logging.INFO:
            root.setLevel(logging.INFO)
        job.status = "running"
        job.update(stage="بدء التشغيل", force=True)
        try:
            job.result = work(job) or {}
            job.status = "done"
            job.update(stage="اكتمل", progress=100, force=True)
        except Exception as exc:
            job.status = "error"
            job.error = f"{type(exc).__name__}: {exc}"
            job.log.append(traceback.format_exc(limit=3)[-600:])
            log.error("Job %s (%s) failed: %s", job.id, job.kind, exc)
        finally:
            job.finished = time.time()
            root.removeHandler(handler)
            root.setLevel(previous)
            job.save()

    def for_project(self, project_dir: Path) -> dict | None:
        """The project's latest job: live if this server runs it, else from disk."""
        project_dir = Path(project_dir)
        live = [j for j in self.jobs.values() if j.project_dir == project_dir]
        if live:
            return max(live, key=lambda j: j.started).to_dict()
        path = project_dir / JOB_FILE
        if not path.is_file():
            return None
        try:
            data = read_json(path)
        except (OSError, ValueError):
            return None
        if data.get("status") in ("queued", "running"):   # the server stopped while it ran
            data["status"] = "interrupted"
            data["stage"] = "توقف (أُعيد تشغيل الخادم): أعد التشغيل للاستئناف من آخر نقطة"
        return data

    def get(self, job_id: str) -> dict | None:
        job = self.jobs.get(job_id)
        return job.to_dict() if job else None
