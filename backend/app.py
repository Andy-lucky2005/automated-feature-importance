from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.jobs.manager import JobAccessDeniedError, JobManager, JobNotFoundError


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
manager = JobManager()


@asynccontextmanager
async def lifespan(_: FastAPI):
    manager.start()
    yield
    manager.close()


app = FastAPI(title="通用自动化特征重要性分析系统", version="2.0.0", lifespan=lifespan)
origins = [item.strip() for item in os.getenv("FI_CORS_ORIGINS", "").split(",") if item.strip()]
if origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Session-Token"],
    )


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' blob: data:; "
        "style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
    )
    return response


def _translate_access_error(exc: Exception) -> None:
    if isinstance(exc, JobAccessDeniedError):
        raise HTTPException(403, "会话凭证无效，无法访问该任务") from exc
    raise HTTPException(404, "任务不存在或会话已结束") from exc


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "methods": 22,
        "storage": "ephemeral",
        "job_ttl_seconds": manager.ttl_seconds,
        "max_concurrent_jobs": manager.max_workers,
    }


@app.post("/api/jobs", status_code=202)
async def create_job(file: UploadFile = File(...), mode: str = Form("fast")):
    if mode not in {"fast", "full"}:
        raise HTTPException(400, "mode 必须为 fast 或 full")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".xlsx", ".xls", ".csv", ".tsv"}:
        raise HTTPException(400, "仅支持 .xlsx、.xls、.csv 和 .tsv")
    content = await file.read()
    if not content:
        raise HTTPException(400, "上传文件为空")
    max_upload_mb = int(os.getenv("FI_MAX_UPLOAD_MB", "100"))
    if len(content) > max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"文件不能超过 {max_upload_mb} MB")
    return manager.create(file.filename or f"dataset{suffix}", content, mode)


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, session_token: str | None = Header(None, alias="X-Session-Token")):
    try:
        manager.authorize(job_id, session_token)
        return manager.get_status(job_id)
    except (JobNotFoundError, JobAccessDeniedError) as exc:
        _translate_access_error(exc)


@app.get("/api/jobs/{job_id}/logs")
def job_logs(job_id: str, after: int = 0, session_token: str | None = Header(None, alias="X-Session-Token")):
    try:
        return manager.get_logs(job_id, session_token, max(0, after))
    except (JobNotFoundError, JobAccessDeniedError) as exc:
        _translate_access_error(exc)


@app.get("/api/jobs/{job_id}/result")
def job_result(job_id: str, session_token: str | None = Header(None, alias="X-Session-Token")):
    try:
        return manager.get_result(job_id, session_token)
    except (JobNotFoundError, JobAccessDeniedError) as exc:
        _translate_access_error(exc)


@app.get("/api/jobs/{job_id}/files/{relative_path:path}")
def job_file(job_id: str, relative_path: str, session_token: str | None = Header(None, alias="X-Session-Token")):
    try:
        return FileResponse(manager.file_path(job_id, session_token, relative_path))
    except (JobNotFoundError, JobAccessDeniedError) as exc:
        _translate_access_error(exc)


@app.delete("/api/jobs/{job_id}", status_code=204)
def dispose_job(job_id: str, session_token: str | None = Header(None, alias="X-Session-Token")):
    try:
        manager.dispose(job_id, session_token)
    except (JobNotFoundError, JobAccessDeniedError) as exc:
        _translate_access_error(exc)


if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
