"""API tests covering upload, validation, templates, records, grouping, and downloads."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import m5svc.api as api_mod
from m5svc.config import H
from m5svc.ensemble import summarize_ensemble


def _mock_run_ensemble(prepared, ensemble_cfg, device=None, batch_size=256, progress_cb=None):
    n = len(prepared.meta)
    levels = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    q = np.zeros((n, H, len(levels)), dtype=np.float32)
    for j, lv in enumerate(levels):
        q[..., j] = 1.0 + lv
    if progress_cb is not None:
        progress_cb(1, 1, "mock_member", n, n)
    return summarize_ensemble(
        q_ens=q,
        levels=levels,
        member_latencies_s={"mock_member": 0.01},
        effective_contexts={"mock_member": min(512, prepared.end_day)},
        total_latency_s=0.01,
    )


def _make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    ens_path = tmp_path / "ensemble.json"
    ens_path.write_text(
        '{"members":[{"name":"mock_member","ctx":512,"path":"ft/mock/finetuned-ckpt"}],'
        '"weights":"equal","quantile_levels":[0.1,0.5,0.9],"val_wrmsse":0.5,"val_wspl":0.4}',
        encoding="utf-8",
    )
    monkeypatch.setattr(api_mod, "ENSEMBLE_JSON_PATH", ens_path)
    monkeypatch.setattr(api_mod, "run_ensemble", _mock_run_ensemble)
    app = api_mod.create_app(jobs_dir=tmp_path / "jobs", check_models=False)
    return TestClient(app)


def _wait_done(client: TestClient, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        data = res.json()
        if data["status"] in ("done", "failed"):
            return data
        time.sleep(0.05)
    raise TimeoutError(f"Job {job_id} did not finish")


def _sample_csv_bytes(n_days: int = 40, sep: str = ",", bom: bool = False) -> bytes:
    rows = []
    for i, (st, cat) in enumerate([("CA", "FOODS"), ("TX", "HOBBIES"), ("WI", "HOUSEHOLD")]):
        r = {
            "id": f"{cat}_1_{i + 1:03d}_{st}_1_evaluation",
            "item_id": f"{cat}_1_{i + 1:03d}",
            "dept_id": f"{cat}_1",
            "cat_id": cat,
            "store_id": f"{st}_1",
            "state_id": st,
        }
        for d in range(1, n_days + 1):
            r[f"d_{d}"] = 2 + (d % 3)
        rows.append(r)
    txt = pd.DataFrame(rows).to_csv(index=False, sep=sep)
    if bom:
        txt = "\ufeff" + txt
    return txt.encode("utf-8")


def test_api_health_and_model_info(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r2 = client.get("/api/model-info")
    assert r2.status_code == 200
    assert r2.json()["members"][0]["name"] == "mock_member"


def test_static_ui_is_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    index = client.get("/")
    assert index.status_code == 200
    assert "M5 Revenue Forecast Service" in index.text
    assert "Data format guide" in index.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/styles.css").status_code == 200


def test_api_happy_path_grouping_and_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    # Semicolon + BOM CSV upload
    csv_bytes = _sample_csv_bytes(n_days=40, sep=";", bom=True)
    res = client.post(
        "/api/forecast",
        files={"sales": ("sales.csv", csv_bytes, "text/csv")},
        data={"history_days": "30"},
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]
    job = _wait_done(client, job_id)
    assert job["status"] == "done"

    rev_tot = client.get(f"/api/jobs/{job_id}/revenue").json()
    rev_state = client.get(f"/api/jobs/{job_id}/revenue?group_by=state_id").json()
    assert np.isclose(
        sum(r["revenue_mean"] for r in rev_state["rows"]),
        rev_tot["total_revenue"],
    )

    dl_rev = client.get(f"/api/jobs/{job_id}/download?kind=revenue&group_by=state_id")
    assert dl_rev.status_code == 200
    assert "state_id" in dl_rev.text

    dl_units = client.get(f"/api/jobs/{job_id}/download?kind=units")
    assert dl_units.status_code == 200
    assert "units_mean" in dl_units.text


def test_api_zip_and_records_and_error_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_client(tmp_path, monkeypatch)

    # ZIP upload
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("sales.csv", _sample_csv_bytes(n_days=35))
    r_zip = client.post(
        "/api/forecast",
        files={"sales": ("sales.zip", buf.getvalue(), "application/zip")},
        data={"history_days": "null"},
    )
    assert r_zip.status_code == 202
    assert _wait_done(client, r_zip.json()["job_id"])["status"] == "done"

    # JSON records endpoint
    recs = pd.read_csv(io.BytesIO(_sample_csv_bytes(n_days=35))).to_dict(orient="records")
    r_rec = client.post("/api/forecast/records", json={"records": recs, "history_days": 30})
    assert r_rec.status_code == 202
    assert _wait_done(client, r_rec.json()["job_id"])["status"] == "done"

    # Missing d_ column -> 422
    bad_df = pd.read_csv(io.BytesIO(_sample_csv_bytes(n_days=35))).drop(columns=["d_10"])
    r_gap = client.post(
        "/api/forecast",
        files={"sales": ("bad.csv", bad_df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert r_gap.status_code == 422
    assert "d_10" in r_gap.json()["detail"]["message"]

    # Missing id -> 422
    no_id = bad_df.drop(columns=["id"])
    r_noid = client.post(
        "/api/forecast",
        files={"sales": ("noid.csv", no_id.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert r_noid.status_code == 422

    # History days < 28 -> 422
    r_short = client.post(
        "/api/forecast",
        files={"sales": ("sales.csv", _sample_csv_bytes(n_days=35), "text/csv")},
        data={"history_days": "14"},
    )
    assert r_short.status_code == 422

    # Calendar not covering horizon -> 422
    cal_df = pd.DataFrame(
        {
            "date": pd.date_range("2015-01-01", periods=40).strftime("%Y-%m-%d"),
            "wm_yr_wk": [11501 + i // 7 for i in range(40)],
            "weekday": ["Thursday"] * 40,
            "wday": [1] * 40,
            "month": [1] * 40,
            "year": [2015] * 40,
            "d": [f"d_{i + 1}" for i in range(40)],
            "event_name_1": [None] * 40,
            "event_type_1": [None] * 40,
            "event_name_2": [None] * 40,
            "event_type_2": [None] * 40,
            "snap_CA": [0] * 40,
            "snap_TX": [0] * 40,
            "snap_WI": [0] * 40,
        }
    )
    r_cal = client.post(
        "/api/forecast",
        files={
            "sales": ("sales.csv", _sample_csv_bytes(n_days=35), "text/csv"),
            "calendar": ("cal.csv", cal_df.to_csv(index=False).encode("utf-8"), "text/csv"),
        },
    )
    assert r_cal.status_code == 422
    assert "Calendar ends on" in r_cal.json()["detail"]["message"]

    # Oversized upload -> 422
    import m5svc.data as data_mod

    monkeypatch.setattr(data_mod, "MAX_UPLOAD_BYTES", 50)
    monkeypatch.setattr(data_mod.read_tabular_bytes, "__defaults__", (50, ()))
    r_big = client.post(
        "/api/forecast",
        files={"sales": ("sales.csv", _sample_csv_bytes(n_days=35), "text/csv")},
    )
    assert r_big.status_code == 422


def test_templates_validate_and_forecast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    t_sales = client.get("/api/templates/sales.csv")
    t_cal = client.get("/api/templates/calendar.csv")
    t_prices = client.get("/api/templates/prices.csv")
    assert t_sales.status_code == 200
    assert t_cal.status_code == 200
    assert t_prices.status_code == 200

    val_res = client.post(
        "/api/validate",
        files={
            "sales": ("sales.csv", t_sales.content, "text/csv"),
            "calendar": ("calendar.csv", t_cal.content, "text/csv"),
            "prices": ("sell_prices.csv", t_prices.content, "text/csv"),
        },
    )
    assert val_res.status_code == 200
    assert val_res.json()["valid"] is True

    fc_res = client.post(
        "/api/forecast",
        files={
            "sales": ("sales.csv", t_sales.content, "text/csv"),
            "calendar": ("calendar.csv", t_cal.content, "text/csv"),
            "prices": ("sell_prices.csv", t_prices.content, "text/csv"),
        },
    )
    assert fc_res.status_code == 202
    assert _wait_done(client, fc_res.json()["job_id"])["status"] == "done"
