"""API integration tests for upload validation, workflow, CSV batching, and audit log."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app
from src.config import DATA_DIR
from src.database import init_db

init_db()
client = TestClient(app)


def test_health_and_overview_endpoints():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    data = ov.json()
    assert "SYNTHETIC" in data["dataset_notice"]
    flagship = data["flagship_example"]
    assert flagship["sample_id"] == "FS-1042"
    assert flagship["before_error"]["verdict"] == "UNSAFE"
    assert flagship["after_error"]["verdict"] == "SAFE"
    assert len(flagship["shap_top_drivers"]) == 3


def test_upload_limits_and_extension_validation():
    # Reject disallowed executable extension
    bad_ext = client.post(
        "/api/reports/upload",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Reject > 5MB upload
    oversized = b"a" * (5 * 1024 * 1024 + 100)
    too_big = client.post(
        "/api/reports/upload",
        files={"file": ("huge.txt", oversized, "text/plain")},
    )
    assert too_big.status_code == 413


def test_full_report_workflow_upload_extract_review_score_audit():
    # 1. Fetch sample certificate and upload it
    samples = client.get("/api/sample-certificates").json()["samples"]
    sample_txt = samples[0]["text"].encode("utf-8")

    up = client.post(
        "/api/reports/upload",
        files={"file": ("certificate_FS-1042.txt", sample_txt, "text/plain")},
    )
    assert up.status_code == 200
    up_json = up.json()
    report_id = up_json["report_id"]
    assert up_json["status"] == "EXTRACTED_AWAITING_REVIEW"
    assert "verdict" not in up_json["extracted"]
    assert up_json["extracted"]["sample_id"] == "FS-1042"

    # 2. Human review corrects 4.2 -> 42.0 ug/kg and submits
    reviewed_records = []
    for rec in up_json["extracted"]["records"]:
        val = 42.0 if rec["parameter"] == "Total Aflatoxins" else rec["value"]
        reviewed_records.append(
            {
                "parameter": rec["parameter"],
                "value": val,
                "unit": rec["unit"],
                "limit": rec["limit"],
                "limit_unit": rec["limit_unit"],
            }
        )

    rev = client.post(
        f"/api/reports/{report_id}/review",
        json={
            "sample_id": "FS-1042",
            "food_type": "Spices (Chilli/Turmeric)",
            "reviewer_name": "Dr. A. Rao",
            "reviewer_notes": "Corrected 0.1x decimal shift against instrument printout.",
            "records": reviewed_records,
        },
    )
    assert rev.status_code == 200
    rev_json = rev.json()
    assert rev_json["overall_verdict"] == "UNSAFE"
    afla = [r for r in rev_json["records"] if r["parameter"] == "Total Aflatoxins"][0]
    assert afla["deterministic_verdict"] == "UNSAFE"
    assert afla["sensitivity_impact"]["flips_unsafe_to_safe_on_0_1x"] is True

    # 3. Verify audit log recorded both EXTRACT_FIELDS and VERIFY_AND_SCORE
    logs = client.get("/api/audit-logs?limit=10").json()["logs"]
    matching = [entry for entry in logs if entry["session_id"] == report_id]
    stages = {entry["stage"] for entry in matching}
    assert {"EXTRACT_FIELDS", "VERIFY_AND_SCORE"} <= stages


def test_csv_upload_validation_and_download():
    # Invalid CSV missing required columns
    bad_csv = b"col_a,col_b\n1,2\n"
    r_bad = client.post(
        "/api/csv/validate",
        files={"file": ("bad.csv", bad_csv, "text/csv")},
    )
    assert r_bad.status_code == 422

    # Valid CSV upload using generated sample_upload_valid.csv
    sample_path = DATA_DIR / "sample_upload_valid.csv"
    assert sample_path.exists()
    r_ok = client.post(
        "/api/csv/validate",
        files={"file": ("sample_upload_valid.csv", sample_path.read_bytes(), "text/csv")},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    batch_id = body["batch_id"]
    assert body["summary"]["total_rows"] > 0

    dl_csv = client.get(f"/api/csv/download/{batch_id}?fmt=csv")
    assert dl_csv.status_code == 200
    assert "deterministic_verdict" in dl_csv.text

    dl_json = client.get(f"/api/csv/download/{batch_id}?fmt=json")
    assert dl_json.status_code == 200
    assert dl_json.json()["batch_id"] == batch_id


def test_sample_pdf_upload_bbox_preview_and_two_step_endpoints():
    pdf_resp = client.get("/api/sample-certificates/cert-fs-1042/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"

    up = client.post(
        "/api/reports/upload",
        files={"file": ("certificate_FS-1042.pdf", pdf_resp.content, "application/pdf")},
    )
    assert up.status_code == 200
    up_json = up.json()
    rid = up_json["report_id"]
    assert up_json["has_preview_image"] is True
    assert up_json["extracted"]["records"][0]["bbox"] is not None

    prev = client.get(f"/api/reports/{rid}/preview.png")
    assert prev.status_code == 200
    assert prev.headers["content-type"] == "image/png"

    recs = [
        {
            "parameter": r["parameter"],
            "value": 42.0 if r["parameter"] == "Total Aflatoxins" else r["value"],
            "unit": r["unit"],
            "limit": r["limit"],
            "limit_unit": r["limit_unit"],
        }
        for r in up_json["extracted"]["records"]
    ]
    payload = {
        "sample_id": "FS-1042",
        "food_type": "Spices (Chilli/Turmeric)",
        "reviewer_name": "Official Reviewer",
        "reviewer_notes": "Checked PDF line highlight",
        "records": recs,
    }
    lim = client.post(f"/api/reports/{rid}/check-limits", json=payload)
    assert lim.status_code == 200
    assert lim.json()["overall_verdict"] == "UNSAFE"

    scored = client.post(f"/api/reports/{rid}/score-anomalies", json=payload)
    assert scored.status_code == 200
    assert scored.json()["overall_verdict"] == "UNSAFE"

    cert_pdf = client.get(f"/api/reports/{rid}/certificate.pdf")
    assert cert_pdf.status_code == 200
    assert cert_pdf.headers["content-type"] == "application/pdf"
    assert cert_pdf.content.startswith(b"%PDF")


def test_quick_limit_and_unit_check_endpoint():
    r = client.post(
        "/api/quick-check",
        json={
            "food_type": "Spices (Chilli/Turmeric)",
            "parameter": "Total Aflatoxins",
            "value": 0.042,
            "unit": "mg/kg",
            "sample_id": "QC-TEST-1",
            "save_to_audit": True,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["normalized_value"] == 42.0
    assert body["verdict"] == "UNSAFE"
    assert len(body["sensitivity"]) == 6
