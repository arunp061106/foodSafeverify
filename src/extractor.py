"""Report field extraction via strict JSON schema (LLM Vision API + deterministic parser).

STRICT BOUNDARY: The extractor ONLY extracts raw reported fields from documents.
It NEVER decides whether a sample is SAFE or UNSAFE.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import re
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader

from src.config import DATA_DIR, GEMINI_API_KEY, LLM_VISION_MODEL, OPENAI_API_KEY, get_limit_lookup


class BoundingBox(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    w: float = Field(..., ge=0.0, le=1.0)
    h: float = Field(..., ge=0.0, le=1.0)


class ExtractedMeasurement(BaseModel):
    parameter: str = Field(..., min_length=1, max_length=120)
    value: float | None = Field(default=None, description="Numeric value if present; null if missing/ND/blank")
    unit: str = Field(default="", max_length=32)
    limit: float | None = Field(default=None, description="Reported regulatory limit if printed on certificate")
    limit_unit: str = Field(default="", max_length=32)
    raw_text_snippet: str = Field(default="", max_length=240)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    bbox: BoundingBox | None = Field(default=None, description="Normalized [0..1] bounding box if extractor observed coordinates")


class ExtractedReportSchema(BaseModel):
    """Strict JSON schema for LLM Vision and text extraction (never contains a verdict)."""

    sample_id: str = Field(..., min_length=1, max_length=64)
    food_type: str = Field(..., min_length=1, max_length=120)
    lab_name: str = Field(default="Synthetic Reference Lab", max_length=160)
    report_date: str = Field(default="", max_length=40)
    records: list[ExtractedMeasurement] = Field(default_factory=list, min_length=1)


EXTRACTION_SYSTEM_PROMPT = (
    "You are a laboratory report transcription assistant. "
    "Extract ONLY the fields present on the food laboratory certificate into the required JSON schema. "
    "NEVER judge or output SAFE/UNSAFE verdicts. If a value is blank, 'ND', or unreadable, set value to null. "
    "Preserve exact reported numbers and units without silently converting units."
)

GEMINI_JSON_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "sample_id": {"type": "STRING"},
        "food_type": {"type": "STRING"},
        "lab_name": {"type": "STRING"},
        "report_date": {"type": "STRING"},
        "records": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "parameter": {"type": "STRING"},
                    "value": {"type": "NUMBER", "nullable": True},
                    "unit": {"type": "STRING"},
                    "limit": {"type": "NUMBER", "nullable": True},
                    "limit_unit": {"type": "STRING"},
                    "raw_text_snippet": {"type": "STRING"},
                    "confidence": {"type": "NUMBER"},
                    "bbox": {
                        "type": "OBJECT",
                        "nullable": True,
                        "properties": {
                            "x": {"type": "NUMBER"},
                            "y": {"type": "NUMBER"},
                            "w": {"type": "NUMBER"},
                            "h": {"type": "NUMBER"},
                        },
                    },
                },
                "required": ["parameter", "unit", "confidence"],
            },
        },
    },
    "required": ["sample_id", "food_type", "records"],
}


def validate_extracted_json(raw_json: str | dict[str, Any]) -> ExtractedReportSchema:
    if isinstance(raw_json, str):
        data = json.loads(raw_json)
    else:
        data = raw_json
    # Defense in depth: strip any unexpected verdict keys if an LLM tries to emit one
    if isinstance(data, dict):
        data.pop("verdict", None)
        data.pop("safe", None)
        data.pop("status", None)
    return ExtractedReportSchema.model_validate(data)


def _call_gemini_vision(image_bytes: bytes, mime_type: str) -> ExtractedReportSchema:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_VISION_MODEL}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": EXTRACTION_SYSTEM_PROMPT}]},
        "contents": [
            {
                "parts": [
                    {"text": "Extract sample metadata and analytical test rows strictly per schema."},
                    {"inline_data": {"mime_type": mime_type, "data": b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_JSON_SCHEMA,
        },
    }
    with httpx.Client(timeout=25.0) as client:
        resp = client.post(url, params={"key": GEMINI_API_KEY}, json=payload)
        resp.raise_for_status()
        body = resp.json()
    text = body["candidates"][0]["content"]["parts"][0]["text"]
    return validate_extracted_json(text)


def _call_openai_vision(image_bytes: bytes, mime_type: str) -> ExtractedReportSchema:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Return valid JSON with keys: sample_id, food_type, lab_name, report_date, "
                            "records (list of {parameter, value, unit, limit, limit_unit, raw_text_snippet, confidence})."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                ],
            },
        ],
    }
    with httpx.Client(timeout=25.0) as client:
        resp = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            json=payload,
        )
        resp.raise_for_status()
        body = resp.json()
    text = body["choices"][0]["message"]["content"]
    return validate_extracted_json(text)


def parse_structured_report_text(
    text: str,
    line_boxes: dict[str, BoundingBox] | None = None,
) -> ExtractedReportSchema:
    """Deterministic parser for text/PDF/certificate transcripts (zero verdict logic)."""
    sample_match = re.search(r"(?:Sample\s*ID|Sample\s*Code|Lab\s*Ref)\s*[:#\-]\s*([A-Za-z0-9\-_]+)", text, re.I)
    food_match = re.search(r"(?:Food\s*(?:Type|Matrix|Sample)|Commodity|Matrix)\s*[:\-]\s*([^\r\n;|]+)", text, re.I)
    lab_match = re.search(r"(?:Lab(?:oratory)?(?:\s*Name)?|Issued\s*By)\s*[:\-]\s*([^\r\n]+)", text, re.I)
    date_match = re.search(r"(?:Report\s*Date|Date|Tested\s*On)\s*[:\-]\s*([0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{2}/[0-9]{2}/[0-9]{4})", text, re.I)

    sample_id = sample_match.group(1).strip() if sample_match else "UNKNOWN-SAMPLE"
    food_type = food_match.group(1).strip() if food_match else "Spices (Chilli/Turmeric)"
    lab_name = lab_match.group(1).strip() if lab_match else "Synthetic Reference Lab"
    report_date = date_match.group(1).strip() if date_match else ""

    records: list[ExtractedMeasurement] = []
    # Pattern 1: pipe or CSV-like rows: Parameter | value | unit | limit | limit_unit
    line_pattern = re.compile(
        r"^\s*(?:[-*]\s*)?(?P<param>[A-Za-z][A-Za-z0-9\s\-/()]+?)\s*(?:\||:|,|\t)\s*"
        r"(?P<val>-?\d+(?:\.\d+)?|NA|N/A|ND|MISSING|BLANK)?\s*"
        r"(?P<unit>[a-zA-Zµμ/0-9]+)?\s*"
        r"(?:(?:\||,|Limit[:\s]+|\bmax\b[:\s]*)\s*(?P<lim>\d+(?:\.\d+)?)\s*(?P<lunit>[a-zA-Zµμ/0-9]+)?)?\s*$",
        re.I,
    )

    known_params = [
        "Total Aflatoxins",
        "Aflatoxin M1",
        "Ochratoxin A",
        "Patulin",
        "Total Mercury",
        "Cadmium",
        "Lead",
        "Arsenic",
    ]
    limit_lookup = get_limit_lookup()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or any(
            line.lower().startswith(prefix)
            for prefix in ("sample", "food", "commodity", "matrix", "lab", "date", "tested", "parameter", "---", "===")
        ):
            continue

        matched_param = None
        for kp in known_params:
            if kp.lower() in line.lower():
                matched_param = kp
                break

        if matched_param:
            after = re.split(re.escape(matched_param), line, flags=re.I, maxsplit=1)[1]
            # Extract numeric reading and unit after parameter name
            nums_and_units = re.findall(
                r"(MISSING|BLANK|N/A|NA|ND|-?\d+(?:\.\d+)?)\s*(µg/kg|μg/kg|ug/kg|mg/100g|mg/kg|g/kg|ppb|ppm)?",
                after,
                re.I,
            )
            val_float: float | None = None
            unit_str = ""
            lim_float: float | None = None
            lim_unit_str = ""

            if nums_and_units:
                raw_v, u = nums_and_units[0]
                if raw_v.upper() not in {"MISSING", "BLANK", "N/A", "NA", "ND"}:
                    val_float = float(raw_v)
                unit_str = u.strip()
                if len(nums_and_units) > 1:
                    raw_l, lu = nums_and_units[-1]
                    if raw_l.upper() not in {"MISSING", "BLANK", "N/A", "NA", "ND"}:
                        lim_float = float(raw_l)
                    lim_unit_str = lu.strip() or unit_str

            if lim_float is None and (food_type, matched_param) in limit_lookup:
                spec = limit_lookup[(food_type, matched_param)]
                lim_float = spec.limit
                lim_unit_str = spec.unit

            matched_box = None
            if line_boxes:
                for snippet_key, box in line_boxes.items():
                    if matched_param.lower() in snippet_key.lower():
                        matched_box = box
                        break

            records.append(
                ExtractedMeasurement(
                    parameter=matched_param,
                    value=val_float,
                    unit=unit_str,
                    limit=lim_float,
                    limit_unit=lim_unit_str,
                    raw_text_snippet=line[:240],
                    confidence=0.94 if unit_str else 0.78,
                    bbox=matched_box,
                )
            )
            continue

        m = line_pattern.match(line)
        if m and m.group("param"):
            raw_v = (m.group("val") or "").strip()
            val_f = None if (not raw_v or raw_v.upper() in {"NA", "N/A", "ND", "MISSING", "BLANK"}) else float(raw_v)
            lim_f = float(m.group("lim")) if m.group("lim") else None
            records.append(
                ExtractedMeasurement(
                    parameter=m.group("param").strip(),
                    value=val_f,
                    unit=(m.group("unit") or "").strip(),
                    limit=lim_f,
                    limit_unit=(m.group("lunit") or m.group("unit") or "").strip(),
                    raw_text_snippet=line[:240],
                    confidence=0.82,
                )
            )

    if not records:
        raise ValueError("No laboratory parameter measurements could be extracted from report text.")

    return ExtractedReportSchema(
        sample_id=sample_id,
        food_type=food_type,
        lab_name=lab_name,
        report_date=report_date,
        records=records,
    )


def extract_report_fields(
    file_bytes: bytes,
    filename: str,
    content_type: str = "",
) -> tuple[ExtractedReportSchema, str]:
    """Extract structured report fields from an uploaded image, PDF, CSV, JSON, or text report."""
    ext = Path(filename).suffix.lower()

    if ext == ".json":
        parsed = validate_extracted_json(file_bytes.decode("utf-8"))
        return parsed, "json_schema_direct"

    if ext == ".csv":
        text = file_bytes.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        if not rows:
            raise ValueError("Uploaded CSV report is empty.")
        sample_id = str(rows[0].get("sample_id") or "CSV-SAMPLE")
        food_type = str(rows[0].get("food_type") or "Spices (Chilli/Turmeric)")
        records: list[ExtractedMeasurement] = []
        for r in rows:
            raw_val = r.get("value")
            val = None if raw_val in (None, "", "NA", "NaN", "nan") else float(raw_val)
            raw_lim = r.get("limit")
            lim = None if raw_lim in (None, "", "NA") else float(raw_lim)
            records.append(
                ExtractedMeasurement(
                    parameter=str(r.get("parameter") or "Unknown"),
                    value=val,
                    unit=str(r.get("unit") or ""),
                    limit=lim,
                    limit_unit=str(r.get("limit_unit") or r.get("unit") or ""),
                    raw_text_snippet=json.dumps(r)[:220],
                    confidence=0.99,
                )
            )
        return (
            ExtractedReportSchema(
                sample_id=sample_id,
                food_type=food_type,
                lab_name="CSV Lab Import",
                records=records,
            ),
            "csv_structured_parser",
        )

    if ext == ".txt":
        parsed = parse_structured_report_text(file_bytes.decode("utf-8"))
        return parsed, "deterministic_text_parser"

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text: list[str] = []
        line_boxes: dict[str, BoundingBox] = {}
        for page_idx, page in enumerate(reader.pages):
            page_w = float(page.mediabox.width or 595.0)
            page_h = float(page.mediabox.height or 842.0)

            def _visitor(text_part: str, _cm: Any, tm: Any, _font: Any, font_size: Any) -> None:
                cleaned = (text_part or "").strip()
                if not cleaned or page_idx != 0:
                    return
                x_pt = float(tm[4])
                y_pt = float(tm[5])
                fs = float(font_size or 11.0)
                x_norm = max(0.0, min(0.95, x_pt / page_w))
                # PDF y=0 is bottom; convert to top-down [0..1]
                y_norm = max(0.0, min(0.96, 1.0 - ((y_pt + fs * 1.1) / page_h)))
                w_norm = max(0.15, min(1.0 - x_norm, (len(cleaned) * fs * 0.55) / page_w))
                h_norm = max(0.022, min(0.06, (fs * 1.6) / page_h))
                line_boxes[cleaned] = BoundingBox(
                    x=round(x_norm, 4),
                    y=round(y_norm, 4),
                    w=round(w_norm, 4),
                    h=round(h_norm, 4),
                )

            txt = page.extract_text(visitor_text=_visitor) or ""
            if txt.strip():
                pages_text.append(txt)

        extracted_text = "\n".join(pages_text).strip()
        if extracted_text:
            parsed = parse_structured_report_text(extracted_text, line_boxes=line_boxes)
            return parsed, "pdf_text_extractor"
        raise ValueError("Uploaded PDF is a scanned image with no embedded text; upload as PNG/JPG with a server Vision key, or use a text-based PDF.")

    # Image upload (.png, .jpg, .jpeg, .webp) -> Server-side LLM Vision API
    mime = content_type if content_type.startswith("image/") else ("image/png" if ext == ".png" else "image/jpeg")
    if GEMINI_API_KEY:
        return _call_gemini_vision(file_bytes, mime), f"gemini_vision:{LLM_VISION_MODEL}"
    if OPENAI_API_KEY:
        return _call_openai_vision(file_bytes, mime), "openai_vision:gpt-4o-mini"

    raise RuntimeError(
        "Image vision extraction requires GEMINI_API_KEY or OPENAI_API_KEY on the server. "
        "Upload a .txt/.pdf/.csv certificate or use a built-in synthetic sample certificate to run without a cloud key."
    )


def build_and_evaluate_extraction_benchmark() -> dict[str, Any]:
    """Generate 24 made-up synthetic lab reports and measure exact per-field extraction accuracy."""
    specs = get_limit_lookup()
    foods = [
        ("Spices (Chilli/Turmeric)", ["Total Aflatoxins", "Cadmium", "Lead", "Arsenic"]),
        ("Liquid Milk", ["Aflatoxin M1", "Lead", "Cadmium", "Arsenic"]),
        ("Apple Juice", ["Patulin", "Lead", "Arsenic", "Cadmium"]),
        ("Wheat", ["Ochratoxin A", "Lead", "Cadmium", "Arsenic"]),
        ("Marine Fish", ["Total Mercury", "Cadmium", "Lead", "Arsenic"]),
    ]

    cases: list[dict[str, Any]] = []
    field_hits = {"sample_id": 0, "food_type": 0, "parameter": 0, "value": 0, "unit": 0, "limit": 0}
    total_records = 0

    for i in range(24):
        food_type, params = foods[i % len(foods)]
        sample_id = f"BENCH-{2001 + i:04d}"
        report_date = f"2026-12-{(i % 28) + 1:02d}"
        truth_records = []
        lines = [
            "SYNTHETIC FOOD TESTING CERTIFICATE (BENCHMARK)",
            f"Lab Name: Regional Synthetic Food Lab #{(i % 4) + 1}",
            f"Sample ID: {sample_id}",
            f"Food Matrix: {food_type}",
            f"Report Date: {report_date}",
            "----------------------------------------",
        ]

        for j, p_name in enumerate(params[:3]):
            spec = specs[(food_type, p_name)]
            # Vary realistic values, decimal shifts, missing readings, and unit variants
            if (i + j) % 9 == 0:
                val: float | None = None
                val_txt = "MISSING"
                unit_txt = spec.unit
            elif (i + j) % 7 == 0:
                val = round(spec.limit * 0.14, 4)  # subtle 0.1x decimal-shifted reading
                val_txt = str(val)
                unit_txt = spec.unit
            elif (i + j) % 8 == 0:
                val = round(-spec.baseline_mean, 4)
                val_txt = str(val)
                unit_txt = spec.unit
            elif (i + j) % 6 == 0 and spec.unit == "ug/kg":
                val = round(spec.limit * 1.4, 3)
                val_txt = str(val)
                unit_txt = "mg/kg"  # wrong unit printed on report
            else:
                val = round(spec.baseline_mean * (0.8 + 0.5 * ((i + j) % 4)), 4)
                val_txt = str(val)
                unit_txt = spec.unit

            truth_records.append(
                {
                    "parameter": p_name,
                    "value": val,
                    "unit": unit_txt,
                    "limit": spec.limit,
                }
            )
            # Alternate certificate formatting styles across reports
            if i % 3 == 0:
                lines.append(f"{p_name} | {val_txt} {unit_txt} | Limit: {spec.limit} {spec.unit}")
            elif i % 3 == 1:
                lines.append(f"- {p_name}: {val_txt} {unit_txt} (Max Limit {spec.limit} {spec.unit})")
            else:
                lines.append(f"{p_name}\t{val_txt} {unit_txt}\t{spec.limit} {spec.unit}")

        raw_text = "\n".join(lines)
        extracted = parse_structured_report_text(raw_text)

        if extracted.sample_id == sample_id:
            field_hits["sample_id"] += 1
        if extracted.food_type == food_type:
            field_hits["food_type"] += 1

        for idx, truth in enumerate(truth_records):
            total_records += 1
            if idx < len(extracted.records):
                pred = extracted.records[idx]
                if pred.parameter == truth["parameter"]:
                    field_hits["parameter"] += 1
                if (pred.value is None and truth["value"] is None) or (
                    pred.value is not None and truth["value"] is not None and abs(pred.value - truth["value"]) < 1e-6
                ):
                    field_hits["value"] += 1
                if pred.unit == truth["unit"]:
                    field_hits["unit"] += 1
                if pred.limit is not None and abs(pred.limit - truth["limit"]) < 1e-6:
                    field_hits["limit"] += 1

        cases.append(
            {
                "report_index": i + 1,
                "sample_id": sample_id,
                "food_type": food_type,
                "raw_text": raw_text,
                "ground_truth": truth_records,
                "extracted": extracted.model_dump(),
            }
        )

    n_reports = len(cases)
    accuracy = {
        "reports_tested": n_reports,
        "records_tested": total_records,
        "sample_id_accuracy": round(field_hits["sample_id"] / n_reports, 4),
        "food_type_accuracy": round(field_hits["food_type"] / n_reports, 4),
        "parameter_accuracy": round(field_hits["parameter"] / total_records, 4),
        "value_accuracy": round(field_hits["value"] / total_records, 4),
        "unit_accuracy": round(field_hits["unit"] / total_records, 4),
        "limit_accuracy": round(field_hits["limit"] / total_records, 4),
        "overall_field_accuracy": round(
            (
                field_hits["sample_id"]
                + field_hits["food_type"]
                + field_hits["parameter"]
                + field_hits["value"]
                + field_hits["unit"]
                + field_hits["limit"]
            )
            / (2 * n_reports + 4 * total_records),
            4,
        ),
        "note": "Evaluated on 24 synthetic text/PDF-style certificates via strict schema extraction. Vision-API image accuracy depends on external LLM provider when configured.",
    }

    out = {"accuracy": accuracy, "reports": cases}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "synthetic_reports_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out
