"""Database models and session management (PostgreSQL primary, SQLite local fallback)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Generator

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from src.config import DATABASE_URL


def _make_engine():
    connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
    return create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)


engine = _make_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


class AuditLogEntry(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    session_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    stage: Mapped[str] = mapped_column(String(48), index=True, nullable=False)
    sample_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    actor: Mapped[str] = mapped_column(String(120), default="system", nullable=False)
    verdict: Mapped[str] = mapped_column(String(32), default="PENDING", nullable=False)
    ml_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    rule_flags_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)


class ReportVerificationRecord(Base):
    __tablename__ = "report_verifications"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(32), nullable=False)
    extraction_mode: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="EXTRACTED", nullable=False)
    extracted_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    verified_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def log_audit_event(
    db: Session,
    *,
    session_id: str,
    stage: str,
    sample_id: str,
    actor: str = "system",
    verdict: str = "PENDING",
    ml_risk_score: float | None = None,
    rule_flags: list[str] | None = None,
    payload: dict[str, Any] | None = None,
) -> AuditLogEntry:
    entry = AuditLogEntry(
        session_id=session_id,
        stage=stage,
        sample_id=sample_id,
        actor=actor,
        verdict=verdict,
        ml_risk_score=ml_risk_score,
        rule_flags_json=json.dumps(rule_flags or []),
        payload_json=json.dumps(payload or {}, default=str),
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry
