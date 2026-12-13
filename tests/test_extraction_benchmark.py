"""Tests for LLM Vision strict JSON schema extraction and >=20-report accuracy benchmark."""

from __future__ import annotations

import io
import json

from PIL import Image
from reportlab.pdfgen import canvas

from src.extractor import (
    build_and_evaluate_extraction_benchmark,
    extract_report_fields,
    validate_extracted_json,
)


def test_strict_schema_strips_verdict_if_llm_emits_one():
    raw = {
        "sample_id": "FS-9901",
        "food_type": "Liquid Milk",
        "verdict": "SAFE",  # unauthorized LLM verdict
        "safe": True,
        "records": [
            {
                "parameter": "Aflatoxin M1",
                "value": 0.72,
                "unit": "ug/kg",
                "limit": 0.5,
                "limit_unit": "ug/kg",
                "confidence": 0.96,
            }
        ],
    }
    validated = validate_extracted_json(json.dumps(raw))
    dumped = validated.model_dump()
    assert "verdict" not in dumped
    assert "safe" not in dumped
    assert validated.records[0].value == 0.72


def test_pdf_certificate_extraction():
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 750, "SYNTHETIC FOOD LAB CERTIFICATE")
    c.drawString(72, 730, "Sample ID: FS-PDF-01")
    c.drawString(72, 710, "Food Matrix: Apple Juice")
    c.drawString(72, 690, "Patulin | 64.5 ug/kg | Limit: 50.0 ug/kg")
    c.drawString(72, 670, "Lead | 0.015 mg/kg | Limit: 0.05 mg/kg")
    c.save()

    extracted, mode = extract_report_fields(buf.getvalue(), "test_cert.pdf", "application/pdf")
    assert mode == "pdf_text_extractor"
    assert extracted.sample_id == "FS-PDF-01"
    assert extracted.food_type == "Apple Juice"
    assert len(extracted.records) == 2
    assert extracted.records[0].value == 64.5


def test_24_made_up_reports_extraction_benchmark():
    benchmark = build_and_evaluate_extraction_benchmark()
    acc = benchmark["accuracy"]
    assert acc["reports_tested"] >= 20
    assert acc["records_tested"] >= 60
    assert acc["sample_id_accuracy"] >= 0.95
    assert acc["parameter_accuracy"] >= 0.95
    assert acc["value_accuracy"] >= 0.95
    assert acc["unit_accuracy"] >= 0.95


def test_image_vision_extraction_schema_with_server_key(monkeypatch):
    # Render a small synthetic PNG certificate in memory
    img = Image.new("RGB", (200, 80), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "sample_id": "FS-IMG-01",
                                            "food_type": "Spices (Chilli/Turmeric)",
                                            "lab_name": "Vision Mock Lab",
                                            "report_date": "2026-12-13",
                                            "verdict": "SAFE",  # should be stripped
                                            "records": [
                                                {
                                                    "parameter": "Total Aflatoxins",
                                                    "value": 4.2,
                                                    "unit": "ug/kg",
                                                    "limit": 30.0,
                                                    "limit_unit": "ug/kg",
                                                    "confidence": 0.95,
                                                }
                                            ],
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return FakeResponse()

    import src.extractor as ext_mod

    monkeypatch.setattr(ext_mod, "GEMINI_API_KEY", "test-server-only-key")
    monkeypatch.setattr(ext_mod.httpx, "Client", FakeClient)

    extracted, mode = extract_report_fields(buf.getvalue(), "cert.png", "image/png")
    assert mode.startswith("gemini_vision:")
    assert extracted.sample_id == "FS-IMG-01"
    assert "verdict" not in extracted.model_dump()
    assert extracted.records[0].value == 4.2
