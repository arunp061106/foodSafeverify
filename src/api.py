"""FastAPI application for FoodSafe Verify."""

from __future__ import annotations

import csv
import io
import json
import math
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field
from pypdf import PdfReader
from reportlab.pdfgen import canvas
from sqlalchemy.orm import Session

from src.config import (
    ALLOWED_REPORT_EXTENSIONS,
    DATA_DIR,
    FRONTEND_DIST_DIR,
    GEMINI_API_KEY,
    MAX_UPLOAD_BYTES,
    OPENAI_API_KEY,
    get_limit_lookup,
    load_limit_specs,
)
from src.data_gen import FLAGSHIP_SAMPLE_ID, load_synthetic_dataset
from src.database import AuditLogEntry, ReportVerificationRecord, get_db, init_db, log_audit_event
from src.extractor import (
    ExtractedMeasurement,
    ExtractedReportSchema,
    build_and_evaluate_extraction_benchmark,
    extract_report_fields,
)
from src.impact import summarize_verdict_impact
from src.model import load_model_artifact, score_dataframe
from src.rules import compute_deterministic_verdict, evaluate_rules

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    load_model_artifact()
    yield


app = FastAPI(
    title="FoodSafe Verify API",
    version="1.0.0",
    description="Food laboratory data integrity verification, deterministic verdict engine, ML anomaly scoring with SHAP, and audit logging.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory caches for downloadable CSV validation reports and rendered report previews
_CSV_REPORT_CACHE: dict[str, list[dict[str, Any]]] = {}
_REPORT_PREVIEW_CACHE: dict[str, tuple[bytes, str]] = {}


def _build_certificate_pdf_bytes(text: str) -> bytes:
    """Render a structured laboratory certificate into a real A4 PDF."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(595, 842))
    y = 780
    for idx, line in enumerate(text.splitlines()):
        if idx == 0:
            c.setFont("Times-Bold", 14)
        elif line.startswith("---"):
            c.setLineWidth(0.75)
            c.line(54, y + 4, 540, y + 4)
            y -= 18
            continue
        else:
            c.setFont("Courier", 10.5)
        c.drawString(54, y, line)
        y -= 24
    c.save()
    return buf.getvalue()


def _render_pdf_preview_png(pdf_bytes: bytes) -> bytes | None:
    """Render first page text lines at their exact PDF coordinates onto a white paper PNG."""
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        page = reader.pages[0]
        page_w = float(page.mediabox.width or 595.0)
        page_h = float(page.mediabox.height or 842.0)
        img_w, img_h = 840, int(840 * (page_h / page_w))
        img = Image.new("RGB", (img_w, img_h), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([1, 1, img_w - 2, img_h - 2], outline=(214, 211, 203), width=2)
        font = ImageFont.load_default()

        items: list[tuple[float, float, str]] = []

        def _visitor(text_part: str, _cm: Any, tm: Any, _font: Any, font_size: Any) -> None:
            cleaned = (text_part or "").strip()
            if not cleaned:
                return
            x_norm = max(0.0, min(0.95, float(tm[4]) / page_w))
            fs = float(font_size or 11.0)
            y_norm = max(0.0, min(0.96, 1.0 - ((float(tm[5]) + fs * 1.1) / page_h)))
            items.append((x_norm, y_norm, cleaned))

        page.extract_text(visitor_text=_visitor)
        if not items:
            return None
        for x_n, y_n, txt in items:
            draw.text((int(x_n * img_w), int(y_n * img_h)), txt, fill=(24, 24, 22), font=font)
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()
    except Exception:
        return None


@lru_cache(maxsize=1)
def _cached_overview_payload() -> dict[str, Any]:
    df = load_synthetic_dataset()
    artifact = load_model_artifact()
    scored_full = score_dataframe(df, artifact=artifact)
    impact = summarize_verdict_impact(scored_full)

    # Flagship real example (FS-1042 Total Aflatoxins)
    flagship_row = scored_full[
        (scored_full["sample_id"] == FLAGSHIP_SAMPLE_ID) & (scored_full["parameter"] == "Total Aflatoxins")
    ].iloc[0]

    # Sample peer rows of FS-1042 to show why ML flags it
    peer_rows = []
    for _, r in scored_full[scored_full["sample_id"] == FLAGSHIP_SAMPLE_ID].iterrows():
        peer_rows.append(
            {
                "parameter": r["parameter"],
                "reported_value": None if pd.isna(r["value"]) else float(r["value"]),
                "unit": r["unit"],
                "limit": float(r["limit"]),
                "deterministic_verdict": r["deterministic_verdict"],
                "ml_risk_score": float(r["ml_risk_score"]),
            }
        )

    flagship_example = {
        "sample_id": str(flagship_row["sample_id"]),
        "food_type": str(flagship_row["food_type"]),
        "parameter": str(flagship_row["parameter"]),
        "citation": str(flagship_row["citation"]),
        "is_official_fssai": bool(flagship_row["is_official_fssai"]),
        "is_synthetic": True,
        "before_error": {
            "value": float(flagship_row["true_value"]),
            "unit": str(flagship_row["true_unit"]),
            "limit": float(flagship_row["limit"]),
            "verdict": str(flagship_row["true_verdict"]),
        },
        "after_error": {
            "error_type": str(flagship_row["error_type"]),
            "error_detail": str(flagship_row["error_detail"]),
            "value": float(flagship_row["value"]),
            "unit": str(flagship_row["unit"]),
            "limit": float(flagship_row["limit"]),
            "verdict": str(flagship_row["naive_observed_verdict"]),
        },
        "rule_flagged": bool(flagship_row["rule_flagged"]),
        "rule_flags": list(flagship_row["rule_flags"]),
        "ml_risk_score": float(flagship_row["ml_risk_score"]),
        "ml_flagged": bool(flagship_row["ml_flagged"]),
        "shap_top_drivers": flagship_row["shap_top_drivers"],
        "sample_peers": peer_rows,
    }

    return {
        "dataset_notice": (
            "SYNTHETIC DATASET (5,000 rows, 1,200 unique sample_ids). "
            "Official limits cite FSSAI Contaminants, Toxins and Residues Regulations, 2011; "
            "all other limits are explicitly marked 'illustrative'. Never interpret synthetic data as real FSSAI findings."
        ),
        "flagship_example": flagship_example,
        "model_metrics": artifact["metrics"],
        "verdict_impact": impact,
    }


def _clean_json_value(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _validate_upload_metadata(filename: str | None, content: bytes) -> str:
    safe_name = Path(filename or "upload").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_REPORT_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_REPORT_EXTENSIONS)}",
        )
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    return safe_name


@app.get("/api/health")
def health(db: Session = Depends(get_db)) -> dict[str, Any]:
    audit_count = db.query(AuditLogEntry).count()
    return {
        "status": "ok",
        "database_connected": True,
        "audit_log_count": audit_count,
        "llm_vision_configured": bool(GEMINI_API_KEY or OPENAI_API_KEY),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
    }


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    return _cached_overview_payload()


@app.get("/api/limits")
def get_limits() -> dict[str, Any]:
    specs = load_limit_specs()
    return {
        "notice": "Limits verified against FSSAI 2011 Regulations carry exact citations; others are marked 'illustrative'.",
        "limits": [
            {
                "food_type": s.food_type,
                "parameter": s.parameter,
                "limit": s.limit,
                "unit": s.unit,
                "citation": s.citation,
                "is_official_fssai": s.is_official_fssai,
            }
            for s in specs
        ],
    }


@app.get("/api/sample-certificates")
def get_sample_certificates() -> dict[str, Any]:
    """Return 3 realistic synthetic lab reports so evaluators can test the full workflow in 1 click."""
    samples = [
        {
            "id": "cert-fs-1042",
            "title": "FS-1042 — Chilli Powder (Looks SAFE on paper, hides 4.2 -> 42.0 typo)",
            "filename": "certificate_FS-1042.txt",
            "text": (
                "SYNTHETIC FOOD LAB CERTIFICATE OF ANALYSIS\n"
                "Lab Name: National Reference Analytical Lab (Synthetic)\n"
                "Sample ID: FS-1042\n"
                "Food Matrix: Spices (Chilli/Turmeric)\n"
                "Report Date: 2026-12-12\n"
                "----------------------------------------\n"
                "Total Aflatoxins | 4.2 ug/kg | Limit: 30.0 ug/kg\n"
                "Cadmium | 0.092 mg/kg | Limit: 0.1 mg/kg\n"
                "Lead | 1.85 mg/kg | Limit: 2.0 mg/kg\n"
                "Arsenic | 0.91 mg/kg | Limit: 1.0 mg/kg\n"
            ),
        },
        {
            "id": "cert-fs-2088",
            "title": "FS-2088 — Liquid Milk (Negative & Unit Mismatch Errors)",
            "filename": "certificate_FS-2088.txt",
            "text": (
                "SYNTHETIC FOOD LAB CERTIFICATE OF ANALYSIS\n"
                "Lab Name: Dairy Quality Verification Lab (Synthetic)\n"
                "Sample ID: FS-2088\n"
                "Food Matrix: Liquid Milk\n"
                "Report Date: 2026-12-12\n"
                "----------------------------------------\n"
                "Aflatoxin M1 | -0.68 ug/kg | Limit: 0.5 ug/kg\n"
                "Lead | 0.015 ug/kg | Limit: 0.02 mg/kg\n"
                "Cadmium | 0.021 mg/kg | Limit: 0.05 mg/kg\n"
                "Arsenic | MISSING mg/kg | Limit: 0.1 mg/kg\n"
            ),
        },
        {
            "id": "cert-fs-3105",
            "title": "FS-3105 — Apple Juice (Clean Passing Sample)",
            "filename": "certificate_FS-3105.txt",
            "text": (
                "SYNTHETIC FOOD LAB CERTIFICATE OF ANALYSIS\n"
                "Lab Name: Beverage Testing Centre (Synthetic)\n"
                "Sample ID: FS-3105\n"
                "Food Matrix: Apple Juice\n"
                "Report Date: 2026-12-12\n"
                "----------------------------------------\n"
                "Patulin | 18.5 ug/kg | Limit: 50.0 ug/kg\n"
                "Lead | 0.014 mg/kg | Limit: 0.05 mg/kg\n"
                "Arsenic | 0.028 mg/kg | Limit: 0.1 mg/kg\n"
                "Cadmium | 0.012 mg/kg | Limit: 0.05 mg/kg\n"
            ),
        },
    ]
    return {"samples": samples}


@app.get("/api/sample-certificates/{sample_id}/pdf")
def download_sample_certificate_pdf(sample_id: str) -> Response:
    """Return a real PDF version of a built-in synthetic certificate for the one-click sample flow."""
    samples = {s["id"]: s for s in get_sample_certificates()["samples"]}
    sample = samples.get(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail="Sample certificate not found.")
    pdf_bytes = _build_certificate_pdf_bytes(sample["text"])
    pdf_name = sample["filename"].replace(".txt", ".pdf")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{pdf_name}"'},
    )


@app.post("/api/reports/upload")
async def upload_report(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Step 1 & 2 of workflow: Upload report -> Extract fields (LLM Vision or deterministic parser)."""
    content = await file.read()
    safe_name = _validate_upload_metadata(file.filename, content)

    try:
        extracted, mode = extract_report_fields(content, safe_name, file.content_type or "")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Extraction failed: {exc}") from exc

    report_id = f"RPT-{uuid.uuid4().hex[:10].upper()}"
    ext = Path(safe_name).suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        _REPORT_PREVIEW_CACHE[report_id] = (content, file.content_type or "image/png")
    elif ext == ".pdf":
        png = _render_pdf_preview_png(content)
        if png is not None:
            _REPORT_PREVIEW_CACHE[report_id] = (png, "image/png")

    record = ReportVerificationRecord(
        id=report_id,
        filename=safe_name,
        file_type=ext,
        extraction_mode=mode,
        status="EXTRACTED_AWAITING_REVIEW",
        extracted_json=extracted.model_dump_json(),
    )
    db.add(record)
    db.commit()

    log_audit_event(
        db,
        session_id=report_id,
        stage="EXTRACT_FIELDS",
        sample_id=extracted.sample_id,
        actor=mode,
        verdict="AWAITING_HUMAN_REVIEW",
        payload={"filename": safe_name, "record_count": len(extracted.records)},
    )

    return {
        "report_id": report_id,
        "filename": safe_name,
        "extraction_mode": mode,
        "has_preview_image": report_id in _REPORT_PREVIEW_CACHE,
        "preview_url": f"/api/reports/{report_id}/preview.png" if report_id in _REPORT_PREVIEW_CACHE else None,
        "status": "EXTRACTED_AWAITING_REVIEW",
        "extracted": extracted.model_dump(),
        "notice": "LLM/parser only extracted raw fields. Human review and deterministic limit checks are required before any verdict.",
    }


@app.get("/api/reports/{report_id}/preview.png")
def get_report_preview(report_id: str) -> Response:
    item = _REPORT_PREVIEW_CACHE.get(report_id)
    if item is None:
        raise HTTPException(status_code=404, detail="No visual preview cached for this report.")
    img_bytes, media_type = item
    return Response(content=img_bytes, media_type=media_type)


class ReviewRowInput(BaseModel):
    parameter: str = Field(..., min_length=1, max_length=120)
    value: float | None = None
    unit: str = Field(default="", max_length=32)
    limit: float | None = None
    limit_unit: str = Field(default="", max_length=32)


class ReviewSubmitRequest(BaseModel):
    sample_id: str = Field(..., min_length=1, max_length=64)
    food_type: str = Field(..., min_length=1, max_length=120)
    reviewer_name: str = Field(default="QA Analyst", min_length=1, max_length=120)
    reviewer_notes: str = Field(default="", max_length=500)
    records: list[ReviewRowInput] = Field(..., min_length=1)


def _prepare_review_df(body: ReviewSubmitRequest) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    limit_lookup = get_limit_lookup()
    rows_for_df: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []

    for r in body.records:
        spec = limit_lookup.get((body.food_type, r.parameter))
        lim = r.limit if r.limit is not None else (spec.limit if spec else None)
        lim_unit = r.limit_unit or (spec.unit if spec else r.unit)
        citation = spec.citation if spec else "illustrative"
        is_official = spec.is_official_fssai if spec else False

        rows_for_df.append(
            {
                "sample_id": body.sample_id,
                "food_type": body.food_type,
                "parameter": r.parameter,
                "value": r.value,
                "unit": r.unit,
                "limit": lim,
                "limit_unit": lim_unit,
                "citation": citation,
                "is_official_fssai": is_official,
            }
        )
        citations.append(
            {
                "parameter": r.parameter,
                "citation": citation,
                "is_official_fssai": is_official,
            }
        )
    return pd.DataFrame(rows_for_df), citations


@app.post("/api/reports/{report_id}/check-limits")
def check_report_limits(
    report_id: str,
    body: ReviewSubmitRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Step 3 of workflow: Deterministic rules and regulatory limit comparison."""
    df_in, citations = _prepare_review_df(body)
    evaluated = evaluate_rules(df_in)

    overall_verdict = "SAFE"
    all_flags: list[str] = []
    rows_out: list[dict[str, Any]] = []
    for idx, row in evaluated.iterrows():
        verdict = str(row["deterministic_verdict"])
        flags = list(row["rule_flags"])
        all_flags.extend(flags)
        if verdict == "UNSAFE":
            overall_verdict = "UNSAFE"
        elif verdict in ("INVALID", "INDETERMINATE") and overall_verdict != "UNSAFE":
            overall_verdict = "HOLD_FOR_DATA_ERROR"

        val_num = None if pd.isna(row["value"]) else float(row["value"])
        lim_num = None if pd.isna(row["limit"]) else float(row["limit"])
        rows_out.append(
            {
                "parameter": str(row["parameter"]),
                "value": _clean_json_value(val_num),
                "unit": str(row["unit"]),
                "limit": _clean_json_value(lim_num),
                "limit_unit": str(row["limit_unit"]),
                "citation": citations[idx]["citation"],
                "is_official_fssai": citations[idx]["is_official_fssai"],
                "normalized_value": _clean_json_value(row["normalized_value"]),
                "deterministic_verdict": verdict,
                "rule_flagged": bool(row["rule_flagged"]),
                "rule_flags": flags,
            }
        )

    log_audit_event(
        db,
        session_id=report_id,
        stage="CHECK_LIMITS",
        sample_id=body.sample_id,
        actor=body.reviewer_name,
        verdict=overall_verdict,
        rule_flags=sorted(set(all_flags)),
        payload={"records_checked": len(rows_out)},
    )
    return {
        "report_id": report_id,
        "sample_id": body.sample_id,
        "overall_verdict": overall_verdict,
        "records": rows_out,
    }


@app.post("/api/reports/{report_id}/score-anomalies")
def score_report_anomalies(
    report_id: str,
    body: ReviewSubmitRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Step 4 of workflow: ML anomaly scoring with SHAP explanations + verdict impact + audit persistence."""
    return submit_human_review(report_id, body, db)


@app.post("/api/reports/{report_id}/review")
def submit_human_review(
    report_id: str,
    body: ReviewSubmitRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Steps 3–7 combined: Human review -> Rules -> ML risk score + SHAP -> Verdict impact -> Audit log."""
    report = db.query(ReportVerificationRecord).filter(ReportVerificationRecord.id == report_id).first()
    if report is None:
        report = ReportVerificationRecord(
            id=report_id,
            filename="manual_review.json",
            file_type=".json",
            extraction_mode="human_entry",
            status="REVIEWED",
        )
        db.add(report)

    df_in, citations = _prepare_review_df(body)
    scored = score_dataframe(df_in)

    results_rows: list[dict[str, Any]] = []
    overall_verdict = "SAFE"
    max_risk = 0.0
    all_flags: list[str] = []

    for idx, row in scored.iterrows():
        verdict = str(row["deterministic_verdict"])
        risk = float(row["ml_risk_score"])
        max_risk = max(max_risk, risk)
        flags = list(row["rule_flags"])
        all_flags.extend(flags)

        if verdict == "UNSAFE":
            overall_verdict = "UNSAFE"
        elif verdict in ("INVALID", "INDETERMINATE") and overall_verdict != "UNSAFE":
            overall_verdict = "HOLD_FOR_DATA_ERROR"

        # Verdict impact simulation: what happens if this reading suffers a 0.1x shift or 10x shift?
        val_num = None if pd.isna(row["value"]) else float(row["value"])
        lim_num = None if pd.isna(row["limit"]) else float(row["limit"])
        shift_01x_verdict = (
            compute_deterministic_verdict(val_num * 0.1, row["unit"], lim_num, row["limit_unit"])[0]
            if val_num is not None and lim_num is not None
            else "INDETERMINATE"
        )
        shift_10x_verdict = (
            compute_deterministic_verdict(val_num * 10.0, row["unit"], lim_num, row["limit_unit"])[0]
            if val_num is not None and lim_num is not None
            else "INDETERMINATE"
        )

        results_rows.append(
            {
                "parameter": str(row["parameter"]),
                "value": _clean_json_value(val_num),
                "unit": str(row["unit"]),
                "limit": _clean_json_value(lim_num),
                "limit_unit": str(row["limit_unit"]),
                "citation": citations[idx]["citation"],
                "is_official_fssai": citations[idx]["is_official_fssai"],
                "normalized_value": _clean_json_value(row["normalized_value"]),
                "deterministic_verdict": verdict,
                "rule_flagged": bool(row["rule_flagged"]),
                "rule_flags": flags,
                "ml_risk_score": risk,
                "ml_flagged": bool(row["ml_flagged"]),
                "shap_top_drivers": row["shap_top_drivers"],
                "sensitivity_impact": {
                    "if_0_1x_decimal_shift": shift_01x_verdict,
                    "if_10x_decimal_shift": shift_10x_verdict,
                    "flips_unsafe_to_safe_on_0_1x": verdict == "UNSAFE" and shift_01x_verdict == "SAFE",
                    "flips_safe_to_unsafe_on_10x": verdict == "SAFE" and shift_10x_verdict == "UNSAFE",
                },
            }
        )

    response_payload = {
        "report_id": report_id,
        "sample_id": body.sample_id,
        "food_type": body.food_type,
        "reviewer_name": body.reviewer_name,
        "reviewer_notes": body.reviewer_notes,
        "overall_verdict": overall_verdict,
        "max_ml_risk_score": round(max_risk, 4),
        "records": results_rows,
    }

    report.status = "VERIFIED"
    report.verified_json = json.dumps(response_payload)
    db.commit()

    log_audit_event(
        db,
        session_id=report_id,
        stage="VERIFY_AND_SCORE",
        sample_id=body.sample_id,
        actor=body.reviewer_name,
        verdict=overall_verdict,
        ml_risk_score=round(max_risk, 4),
        rule_flags=sorted(set(all_flags)),
        payload={"reviewer_notes": body.reviewer_notes, "records_checked": len(results_rows)},
    )
    return response_payload


@app.post("/api/csv/validate")
async def validate_csv_upload(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Validate uploaded CSV against required columns, run rules + ML + SHAP, and cache downloadable report."""
    content = await file.read()
    safe_name = _validate_upload_metadata(file.filename, content)
    if Path(safe_name).suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="CSV validation endpoint requires a .csv file.")

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV syntax: {exc}") from exc

    required_cols = {"sample_id", "food_type", "parameter", "value", "unit"}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"CSV missing required columns: {missing_cols}. Expected at least {sorted(required_cols)}.",
        )
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV has zero data rows.")
    if len(df) > 10000:
        raise HTTPException(status_code=413, detail="CSV row limit exceeded (max 10,000 rows per batch).")

    # Fill missing limits from reference lookup where available
    limit_lookup = get_limit_lookup()
    if "limit" not in df.columns:
        df["limit"] = None
    if "limit_unit" not in df.columns:
        df["limit_unit"] = None
    if "citation" not in df.columns:
        df["citation"] = ""

    for idx, row in df.iterrows():
        spec = limit_lookup.get((str(row["food_type"]), str(row["parameter"])))
        if pd.isna(row.get("limit")) and spec is not None:
            df.at[idx, "limit"] = spec.limit
        if (pd.isna(row.get("limit_unit")) or not str(row.get("limit_unit") or "").strip()) and spec is not None:
            df.at[idx, "limit_unit"] = spec.unit
        if not str(row.get("citation") or "").strip():
            df.at[idx, "citation"] = spec.citation if spec is not None else "illustrative"

    scored = score_dataframe(df)
    batch_id = f"CSV-{uuid.uuid4().hex[:10].upper()}"

    records_out: list[dict[str, Any]] = []
    for _, row in scored.iterrows():
        records_out.append(
            {
                "sample_id": str(row["sample_id"]),
                "food_type": str(row["food_type"]),
                "parameter": str(row["parameter"]),
                "value": _clean_json_value(None if pd.isna(row["value"]) else float(row["value"])),
                "unit": str(row["unit"]) if not pd.isna(row["unit"]) else "",
                "limit": _clean_json_value(None if pd.isna(row["limit"]) else float(row["limit"])),
                "limit_unit": str(row["limit_unit"]) if not pd.isna(row["limit_unit"]) else "",
                "citation": str(row["citation"]),
                "deterministic_verdict": str(row["deterministic_verdict"]),
                "rule_flagged": bool(row["rule_flagged"]),
                "rule_flags": list(row["rule_flags"]),
                "ml_risk_score": float(row["ml_risk_score"]),
                "ml_flagged": bool(row["ml_flagged"]),
                "shap_top_drivers": row["shap_top_drivers"],
            }
        )

    _CSV_REPORT_CACHE[batch_id] = records_out

    summary = {
        "total_rows": len(records_out),
        "unsafe_count": sum(1 for r in records_out if r["deterministic_verdict"] == "UNSAFE"),
        "safe_count": sum(1 for r in records_out if r["deterministic_verdict"] == "SAFE"),
        "invalid_or_indeterminate_count": sum(
            1 for r in records_out if r["deterministic_verdict"] in ("INVALID", "INDETERMINATE")
        ),
        "rule_flagged_count": sum(1 for r in records_out if r["rule_flagged"]),
        "ml_flagged_count": sum(1 for r in records_out if r["ml_flagged"]),
        "rule_missed_ml_flagged_count": sum(
            1 for r in records_out if (not r["rule_flagged"]) and r["ml_flagged"]
        ),
    }

    log_audit_event(
        db,
        session_id=batch_id,
        stage="CSV_BATCH_VALIDATION",
        sample_id=f"BATCH({len(records_out)} rows)",
        actor="csv_upload",
        verdict=f"UNSAFE:{summary['unsafe_count']}/SAFE:{summary['safe_count']}",
        ml_risk_score=max((r["ml_risk_score"] for r in records_out), default=0.0),
        payload={"filename": safe_name, **summary},
    )

    return {
        "batch_id": batch_id,
        "filename": safe_name,
        "summary": summary,
        "records": records_out[:250],
        "truncated": len(records_out) > 250,
    }


@app.get("/api/csv/download/{batch_id}")
def download_csv_report(batch_id: str, fmt: str = Query(default="csv", pattern="^(csv|json)$")) -> Response:
    records = _CSV_REPORT_CACHE.get(batch_id)
    if records is None:
        raise HTTPException(status_code=404, detail="Batch report ID not found.")

    if fmt == "json":
        return Response(
            content=json.dumps({"batch_id": batch_id, "records": records}, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="foodsafe_report_{batch_id}.json"'},
        )

    output = io.StringIO()
    fieldnames = [
        "sample_id",
        "food_type",
        "parameter",
        "value",
        "unit",
        "limit",
        "limit_unit",
        "citation",
        "deterministic_verdict",
        "rule_flagged",
        "rule_flags",
        "ml_risk_score",
        "ml_flagged",
        "top_shap_driver",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for r in records:
        top_driver = ""
        if r["shap_top_drivers"]:
            d0 = r["shap_top_drivers"][0]
            top_driver = f"{d0['label']} ({d0['shap_impact']:+.3f})"
        writer.writerow(
            {
                "sample_id": r["sample_id"],
                "food_type": r["food_type"],
                "parameter": r["parameter"],
                "value": r["value"],
                "unit": r["unit"],
                "limit": r["limit"],
                "limit_unit": r["limit_unit"],
                "citation": r["citation"],
                "deterministic_verdict": r["deterministic_verdict"],
                "rule_flagged": r["rule_flagged"],
                "rule_flags": ";".join(r["rule_flags"]),
                "ml_risk_score": r["ml_risk_score"],
                "ml_flagged": r["ml_flagged"],
                "top_shap_driver": top_driver,
            }
        )

    return PlainTextResponse(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="foodsafe_report_{batch_id}.csv"'},
    )


@app.get("/api/csv/sample")
def download_sample_csv() -> Response:
    sample_path = DATA_DIR / "sample_upload_valid.csv"
    if not sample_path.exists():
        load_synthetic_dataset()
    return FileResponse(
        path=sample_path,
        media_type="text/csv",
        filename="sample_upload_valid.csv",
    )


@app.get("/api/extraction-benchmark")
def get_extraction_benchmark() -> dict[str, Any]:
    path = DATA_DIR / "synthetic_reports_benchmark.json"
    if not path.exists():
        data = build_and_evaluate_extraction_benchmark()
    else:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    return {
        "accuracy": data["accuracy"],
        "sample_reports": data["reports"][:5],
    }


class QuickCheckRequest(BaseModel):
    food_type: str = Field(..., min_length=1, max_length=120)
    parameter: str = Field(..., min_length=1, max_length=120)
    value: float
    unit: str = Field(..., min_length=1, max_length=32)
    sample_id: str = Field(default="QUICK-CHECK", max_length=64)
    save_to_audit: bool = False


@app.post("/api/quick-check")
def run_quick_limit_check(
    body: QuickCheckRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Deterministic instant limit & unit conversion check with unit/decimal sensitivity matrix."""
    lookup = get_limit_lookup()
    spec = lookup.get((body.food_type, body.parameter))
    if spec is None:
        raise HTTPException(
            status_code=404,
            detail=f"No regulatory limit configured for '{body.parameter}' in '{body.food_type}'.",
        )

    verdict, norm_val = compute_deterministic_verdict(body.value, body.unit, spec.limit, spec.unit)
    pct_of_limit = round((norm_val / spec.limit) * 100.0, 2) if norm_val is not None else None

    # Sensitivity matrix across common transcription & unit mistakes
    scenarios = [
        ("As entered", body.value, body.unit),
        ("If 10x larger (decimal right)", body.value * 10.0, body.unit),
        ("If 10x smaller (decimal left)", body.value * 0.1, body.unit),
        ("If unit is actually mg/kg", body.value, "mg/kg"),
        ("If unit is actually ug/kg", body.value, "ug/kg"),
        ("If unit is actually mg/100g", body.value, "mg/100g"),
    ]
    sensitivity: list[dict[str, Any]] = []
    for label, s_val, s_unit in scenarios:
        s_verdict, s_norm = compute_deterministic_verdict(s_val, s_unit, spec.limit, spec.unit)
        sensitivity.append(
            {
                "scenario": label,
                "test_value": round(s_val, 6),
                "test_unit": s_unit,
                "normalized_value": round(s_norm, 6) if s_norm is not None else None,
                "verdict": s_verdict,
            }
        )

    if body.save_to_audit:
        log_audit_event(
            db,
            session_id=f"QC-{uuid.uuid4().hex[:8].upper()}",
            stage="QUICK_LIMIT_CHECK",
            sample_id=body.sample_id or "QUICK-CHECK",
            actor="inspector_quick_check",
            verdict=verdict,
            payload={
                "food_type": body.food_type,
                "parameter": body.parameter,
                "value": body.value,
                "unit": body.unit,
                "normalized_value": norm_val,
                "limit": spec.limit,
                "limit_unit": spec.unit,
            },
        )

    return {
        "food_type": spec.food_type,
        "parameter": spec.parameter,
        "reported_value": body.value,
        "reported_unit": body.unit,
        "normalized_value": round(norm_val, 6) if norm_val is not None else None,
        "limit": spec.limit,
        "limit_unit": spec.unit,
        "pct_of_limit": pct_of_limit,
        "citation": spec.citation,
        "is_official_fssai": spec.is_official_fssai,
        "verdict": verdict,
        "sensitivity": sensitivity,
    }


@app.get("/api/reports/{report_id}/certificate.pdf")
def download_verification_certificate_pdf(
    report_id: str,
    db: Session = Depends(get_db),
) -> Response:
    """Generate a downloadable PDF Verification Certificate for a reviewed report."""
    report = db.query(ReportVerificationRecord).filter(ReportVerificationRecord.id == report_id).first()
    if report is None or not report.verified_json or report.verified_json == "{}":
        raise HTTPException(status_code=404, detail="Verified report not found.")

    verified = json.loads(report.verified_json)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(595, 842))
    c.setFont("Times-Bold", 16)
    c.drawString(50, 790, "FoodSafe Verify — Laboratory Verification Certificate")
    c.setFont("Helvetica", 10)
    c.drawString(50, 768, f"Report ID: {verified['report_id']}   |   Sample ID: {verified['sample_id']}   |   Food: {verified['food_type']}")
    c.drawString(50, 752, f"Reviewer: {verified['reviewer_name']}   |   Overall Verdict: {verified['overall_verdict']}")
    if verified.get("reviewer_notes"):
        c.drawString(50, 736, f"Notes: {str(verified['reviewer_notes'])[:95]}")
    c.setLineWidth(1.0)
    c.line(50, 722, 545, 722)

    y = 696
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(50, y, "Parameter")
    c.drawString(185, y, "Confirmed")
    c.drawString(275, y, "Limit")
    c.drawString(365, y, "Verdict")
    c.drawString(435, y, "ML Error Risk")
    y -= 16
    c.setFont("Helvetica", 9.5)
    for r in verified.get("records", []):
        val_txt = "MISSING" if r["value"] is None else f"{r['value']} {r['unit']}"
        lim_txt = f"{r['limit']} {r['limit_unit']}" if r["limit"] is not None else "—"
        risk_txt = f"{round(float(r['ml_risk_score']) * 100, 1)}%"
        c.drawString(50, y, str(r["parameter"])[:24])
        c.drawString(185, y, val_txt[:16])
        c.drawString(275, y, lim_txt[:16])
        c.drawString(365, y, str(r["deterministic_verdict"]))
        c.drawString(435, y, risk_txt)
        y -= 14
        c.setFont("Helvetica", 8)
        c.drawString(58, y, f"Source: {str(r['citation'])[:90]}")
        c.setFont("Helvetica", 9.5)
        y -= 18
        if y < 90:
            break

    c.setLineWidth(0.5)
    c.line(50, 74, 545, 74)
    c.setFont("Helvetica", 8)
    c.drawString(50, 58, "Deterministic limit check certificate. Verdicts are never generated by an LLM.")
    c.save()

    return Response(
        content=buf.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="verification_{report_id}.pdf"'},
    )


@app.get("/api/audit-logs")
def get_audit_logs(limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = (
        db.query(AuditLogEntry)
        .order_by(AuditLogEntry.id.desc())
        .limit(limit)
        .all()
    )
    return {
        "logs": [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat() if r.created_at else "",
                "session_id": r.session_id,
                "stage": r.stage,
                "sample_id": r.sample_id,
                "actor": r.actor,
                "verdict": r.verdict,
                "ml_risk_score": r.ml_risk_score,
                "rule_flags": json.loads(r.rule_flags_json),
                "payload": json.loads(r.payload_json),
            }
            for r in rows
        ]
    }


# Serve built React frontend in production/deployed mode
if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> Response:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(
            FRONTEND_DIST_DIR / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
