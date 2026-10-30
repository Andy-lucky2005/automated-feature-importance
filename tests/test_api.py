import time
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.app import app


def test_upload_status_and_logs(monkeypatch, tmp_path: Path):
    import backend.app as app_module
    import backend.jobs.manager as manager_module

    def fake_pipeline(job_id, source_path, output_dir, mode, log):
        log("success", "fake pipeline complete", {"stage": "bootstrap"})
        (output_dir / "result.json").write_text('{"job_id":"' + job_id + '"}', encoding="utf-8")
        return type("Result", (), {"files": []})()

    manager = manager_module.JobManager(tmp_path / "jobs")
    monkeypatch.setattr(app_module, "manager", manager)
    monkeypatch.setattr(manager_module, "run_pipeline", fake_pipeline)
    source = pd.DataFrame({"id": range(8), "target": range(8), "a": range(8), "b": range(8)})
    csv = source.to_csv(index=False).encode()
    with TestClient(app) as client:
        response = client.post("/api/jobs", files={"file": ("data.csv", csv, "text/csv")}, data={"mode": "fast"})
        assert response.status_code == 202
        job = response.json()
        job_id = job["job_id"]
        headers = {"X-Session-Token": job["session_token"]}
        assert client.get(f"/api/jobs/{job_id}").status_code == 403
        assert client.get(f"/api/jobs/{job_id}", headers={"X-Session-Token": "wrong"}).status_code == 403
        for _ in range(40):
            status = client.get(f"/api/jobs/{job_id}", headers=headers).json()
            if status["status"] == "completed":
                break
            time.sleep(0.025)
        assert status["status"] == "completed"
        logs = client.get(f"/api/jobs/{job_id}/logs", headers=headers).json()
        assert logs["next"] >= 2
        assert client.get(f"/api/jobs/{job_id}/result", headers=headers).status_code == 200
        assert client.delete(f"/api/jobs/{job_id}", headers=headers).status_code == 204
        assert client.get(f"/api/jobs/{job_id}", headers=headers).status_code == 404


def test_jobs_are_isolated(monkeypatch, tmp_path: Path):
    import backend.app as app_module
    import backend.jobs.manager as manager_module

    def fake_pipeline(job_id, source_path, output_dir, mode, log):
        (output_dir / "result.json").write_text('{"job_id":"' + job_id + '"}', encoding="utf-8")
        return type("Result", (), {"files": []})()

    manager = manager_module.JobManager(tmp_path / "isolated-jobs")
    monkeypatch.setattr(app_module, "manager", manager)
    monkeypatch.setattr(manager_module, "run_pipeline", fake_pipeline)
    csv = pd.DataFrame({"id": range(8), "target": range(8), "a": range(8), "b": range(8)}).to_csv(index=False).encode()
    with TestClient(app) as client:
        first = client.post("/api/jobs", files={"file": ("a.csv", csv)}, data={"mode": "fast"}).json()
        second = client.post("/api/jobs", files={"file": ("b.csv", csv)}, data={"mode": "fast"}).json()
        wrong_headers = {"X-Session-Token": second["session_token"]}
        assert client.get(f"/api/jobs/{first['job_id']}", headers=wrong_headers).status_code == 403
