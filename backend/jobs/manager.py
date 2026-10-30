from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import shutil
import tempfile
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend.analysis.pipeline import run_pipeline


class JobNotFoundError(FileNotFoundError):
    pass


class JobAccessDeniedError(PermissionError):
    pass


class JobCancelledError(RuntimeError):
    pass


class JobManager:
    """Owns isolated, short-lived analysis jobs and their in-memory credentials."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        ttl_seconds: int | None = None,
        max_workers: int | None = None,
        cleanup_interval: int = 60,
    ):
        self._temporary_root = None
        if root is None:
            configured_root = os.getenv("FI_TEMP_ROOT")
            if configured_root:
                root = Path(configured_root) / "feature-insight-jobs"
            else:
                self._temporary_root = tempfile.TemporaryDirectory(prefix="feature-insight-")
                root = Path(self._temporary_root.name)
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        # Only UUID-shaped job directories are ours. This prevents a bad
        # FI_TEMP_ROOT configuration from touching unrelated files.
        for child in self.root.iterdir():
            if child.is_dir() and len(child.name) == 32 and all(char in "0123456789abcdef" for char in child.name):
                shutil.rmtree(child, ignore_errors=True)
        self.ttl_seconds = ttl_seconds or int(os.getenv("FI_JOB_TTL_SECONDS", "3600"))
        self.max_workers = max_workers or int(os.getenv("FI_MAX_CONCURRENT_JOBS", "2"))
        self.cleanup_interval = cleanup_interval
        self._lock = threading.RLock()
        self._credentials: dict[str, str] = {}
        self._last_access: dict[str, float] = {}
        self._disposed: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="feature-job")
        self._stop_event = threading.Event()
        self._cleanup_thread: threading.Thread | None = None
        self._closed = False

    def start(self) -> None:
        if self._cleanup_thread and self._cleanup_thread.is_alive():
            return
        self._stop_event.clear()
        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True, name="job-cleanup")
        self._cleanup_thread.start()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._cleanup_thread:
            self._cleanup_thread.join(timeout=2)
        with self._lock:
            job_ids = list(self._credentials)
            self._disposed.update(job_ids)
            self._credentials.clear()
            self._last_access.clear()
        self._executor.shutdown(wait=False, cancel_futures=True)
        for job_id in job_ids:
            path = self.root / job_id
            if path.parent == self.root:
                shutil.rmtree(path, ignore_errors=True)
        if self._temporary_root is not None:
            self._temporary_root.cleanup()

    def create(self, filename: str, content: bytes, mode: str) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("任务服务已关闭")
        job_id = uuid4().hex
        session_token = secrets.token_urlsafe(32)
        job_dir = self.root / job_id
        upload_dir = job_dir / "uploads"
        upload_dir.mkdir(parents=True)
        safe_name = Path(filename).name or "dataset.xlsx"
        source_path = upload_dir / safe_name
        source_path.write_bytes(content)
        status = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "stage": "queued",
            "mode": mode,
            "filename": safe_name,
            "created_at": self._now(),
            "updated_at": self._now(),
            "expires_in_seconds": self.ttl_seconds,
            "error": None,
        }
        with self._lock:
            self._credentials[job_id] = self._digest(session_token)
            self._touch(job_id)
            self._write_status(job_dir, status)
        self._executor.submit(self._run, job_id, source_path, mode)
        return {**status, "session_token": session_token}

    def authorize(self, job_id: str, session_token: str | None) -> None:
        with self._lock:
            expected = self._credentials.get(job_id)
            if expected is None or job_id in self._disposed:
                raise JobNotFoundError(job_id)
            actual = self._digest(session_token or "")
            if not hmac.compare_digest(expected, actual):
                raise JobAccessDeniedError(job_id)
            self._touch(job_id)

    def dispose(self, job_id: str, session_token: str | None) -> None:
        self.authorize(job_id, session_token)
        with self._lock:
            self._disposed.add(job_id)
            self._credentials.pop(job_id, None)
            self._last_access.pop(job_id, None)
            status = self._read_status(job_id)
            if status.get("status") not in {"queued", "running"}:
                self._remove_job(job_id)
                return
            # Remove the uploaded source immediately. The worker observes cancellation at
            # its next progress event and then removes all generated artifacts.
            upload_dir = self.root / job_id / "uploads"
            if upload_dir.exists():
                shutil.rmtree(upload_dir, ignore_errors=True)

    def get_status(self, job_id: str, session_token: str | None = None) -> dict[str, Any]:
        if session_token is not None:
            self.authorize(job_id, session_token)
        return self._read_status(job_id)

    def get_logs(self, job_id: str, session_token: str | None, after: int = 0) -> dict[str, Any]:
        self.authorize(job_id, session_token)
        path = self._job_dir(job_id) / "logs.jsonl"
        events = []
        if path.exists():
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return {"events": events[after:], "next": len(events)}

    def get_result(self, job_id: str, session_token: str | None) -> dict[str, Any]:
        self.authorize(job_id, session_token)
        path = self._job_dir(job_id) / "result.json"
        if not path.exists():
            raise JobNotFoundError("result")
        return json.loads(path.read_text(encoding="utf-8"))

    def file_path(self, job_id: str, session_token: str | None, relative: str) -> Path:
        self.authorize(job_id, session_token)
        root = self._job_dir(job_id).resolve()
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise JobNotFoundError(relative)
        return path

    def cleanup_expired(self) -> int:
        now = datetime.now(timezone.utc).timestamp()
        removed = 0
        with self._lock:
            for job_id, last_access in list(self._last_access.items()):
                if now - last_access < self.ttl_seconds:
                    continue
                self._disposed.add(job_id)
                self._credentials.pop(job_id, None)
                self._last_access.pop(job_id, None)
                status = self._read_status(job_id, missing_ok=True)
                if status.get("status") not in {"queued", "running"}:
                    self._remove_job(job_id)
                removed += 1
        return removed

    def _run(self, job_id: str, source_path: Path, mode: str) -> None:
        job_dir = self.root / job_id
        try:
            if self._is_disposed(job_id):
                raise JobCancelledError("会话已结束")
            status = self._read_status(job_id)
            status.update(status="running", stage="dataset", progress=2, updated_at=self._now())
            self._write_status(job_dir, status)
            stage_progress = {"dataset": 8, "tuning": 15, "methods": 35, "summary": 72, "ga": 80, "bootstrap": 90}

            def log(level: str, message: str, details: dict | None = None):
                if self._is_disposed(job_id):
                    raise JobCancelledError("会话已结束，任务已取消")
                event = {"timestamp": self._now(), "level": level, "message": message, "details": details or {}}
                with self._lock:
                    with (job_dir / "logs.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                stage = (details or {}).get("stage")
                current = self._read_status(job_id)
                if stage in stage_progress:
                    current["stage"] = stage
                    current["progress"] = max(current.get("progress", 0), stage_progress[stage])
                if stage == "methods" and "index" in (details or {}):
                    current["progress"] = 35 + int(35 * details["index"] / 22)
                current["updated_at"] = self._now()
                self._write_status(job_dir, current)

            log("stage", "分析任务已启动", {"stage": "dataset"})
            result = run_pipeline(job_id, source_path, job_dir, mode, log)
            status = self._read_status(job_id)
            status.update(status="completed", stage="completed", progress=100, updated_at=self._now(), files=len(result.files))
            self._write_status(job_dir, status)
            log("success", "完整分析流程执行完毕", {"stage": "completed"})
        except JobCancelledError:
            pass
        except Exception as exc:
            if not self._is_disposed(job_id):
                (job_dir / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
                status = self._read_status(job_id, missing_ok=True)
                status.update(status="failed", stage="failed", updated_at=self._now(), error=str(exc))
                self._write_status(job_dir, status)
                try:
                    log("error", f"任务失败：{exc}", {"stage": "failed"})
                except Exception:
                    pass
        finally:
            source_path.unlink(missing_ok=True)
            if self._is_disposed(job_id):
                with self._lock:
                    self._remove_job(job_id)

    def _cleanup_loop(self) -> None:
        while not self._stop_event.wait(self.cleanup_interval):
            self.cleanup_expired()

    def _job_dir(self, job_id: str) -> Path:
        if len(job_id) != 32 or not job_id.isalnum():
            raise JobNotFoundError(job_id)
        path = self.root / job_id
        if not path.is_dir():
            raise JobNotFoundError(job_id)
        return path

    def _read_status(self, job_id: str, missing_ok: bool = False) -> dict[str, Any]:
        try:
            path = self._job_dir(job_id) / "status.json"
            if not path.exists():
                raise JobNotFoundError(job_id)
            return json.loads(path.read_text(encoding="utf-8"))
        except JobNotFoundError:
            if missing_ok:
                return {}
            raise

    def _write_status(self, job_dir: Path, status: dict[str, Any]) -> None:
        with self._lock:
            path = job_dir / "status.json"
            temporary = job_dir / "status.json.tmp"
            temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(path)

    def _remove_job(self, job_id: str) -> None:
        path = self.root / job_id
        if path.parent == self.root and path.exists():
            shutil.rmtree(path, ignore_errors=True)
        self._credentials.pop(job_id, None)
        self._last_access.pop(job_id, None)
        self._disposed.discard(job_id)

    def _is_disposed(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._disposed

    def _touch(self, job_id: str) -> None:
        self._last_access[job_id] = datetime.now(timezone.utc).timestamp()

    @staticmethod
    def _digest(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
