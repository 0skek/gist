from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

from sqlalchemy import String, DateTime, Integer, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import settings


class Base(DeclarativeBase):
    pass


def _utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    status: Mapped[str] = mapped_column(String(32), default="PENDING")  # PENDING/RUNNING/SUCCEEDED/FAILED
    stage: Mapped[str] = mapped_column(String(64), default="init")
    progress_percent: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now)

    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    artifact_dir: Mapped[str] = mapped_column(String(512))

    transcript_json_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    screen_timeline_json_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    report_json_path: Mapped[str | None] = mapped_column(String(512), nullable=True)

    error_message: Mapped[str | None] = mapped_column(String(4000), nullable=True)


def _db_url() -> str:
    os.makedirs(os.path.dirname(os.path.abspath(os.path.join(settings.storage_root, "meetings.db"))), exist_ok=True)
    db_path = os.path.abspath(os.path.join(settings.storage_root, "meetings.db"))
    return f"sqlite:///{db_path}"


engine = create_engine(
    _db_url(),
    connect_args={"check_same_thread": False},
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)

