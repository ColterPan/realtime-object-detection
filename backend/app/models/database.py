"""SQLAlchemy 2.0 async models and session management.

Schema note -- `detections.detection_data` (JSONB) and the normalised
`detected_objects` rows hold the same information deliberately. This is not an
oversight:

* JSONB replays the exact API response, including fields added later, without a
  migration or a join.
* Normalised rows make aggregate queries ("top classes this week") indexable.
  Extracting those from JSONB would mean a sequential scan of every row.

The cost is write amplification, bounded by only normalising image detections
and a sampled subset of video frames (a 1800-frame video would otherwise
generate tens of thousands of rows nobody queries individually).
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator
from datetime import datetime
from typing import Annotated, Any

from fastapi import Depends
from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.core.config import Settings
from app.core.logging_config import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Declarative base for all models."""


class Detection(Base):
    """One detection request and its outcome."""

    __tablename__ = "detections"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    request_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    user_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)

    source_type: Mapped[str] = mapped_column(String(16), nullable=False)
    image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    # SHA-256 of the source bytes: the cache key, and how duplicate uploads are
    # recognised without storing the file twice.
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)

    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    iou_threshold: Mapped[float] = mapped_column(Float, nullable=False)

    processing_time_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    queue_wait_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    objects_detected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    image_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    image_height: Mapped[int | None] = mapped_column(Integer, nullable=True)

    detection_data: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict
    )

    status: Mapped[str] = mapped_column(String(16), nullable=False, default="success")
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    objects: Mapped[list[DetectedObject]] = relationship(
        back_populates="detection",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    __table_args__ = (
        # Composite, ordered to match the history endpoint's actual query:
        # filter by user, sort by recency. A plain index on created_at alone
        # would still require a sort for per-user queries.
        Index("ix_detections_user_created", "user_id", "created_at"),
        Index("ix_detections_request_id", "request_id"),
        Index("ix_detections_content_hash", "content_hash"),
        Index("ix_detections_created_at", "created_at"),
    )


class DetectedObject(Base):
    """One detected object. Normalised for aggregate queries."""

    __tablename__ = "detected_objects"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    detection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("detections.id", ondelete="CASCADE"),
        nullable=False,
    )

    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    class_name: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)

    bbox_x1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x2: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y2: Mapped[float] = mapped_column(Float, nullable=False)

    # Null for images; frame index for video.
    frame_number: Mapped[int | None] = mapped_column(Integer, nullable=True)

    detection: Mapped[Detection] = relationship(back_populates="objects")

    __table_args__ = (
        Index("ix_detected_objects_detection_id", "detection_id"),
        Index("ix_detected_objects_class_name", "class_name"),
    )


# ---------------------------------------------------------------------------
# Engine / session lifecycle
# ---------------------------------------------------------------------------

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def init_engine(settings: Settings) -> AsyncEngine:
    """Create the engine and session factory. Called once at startup."""
    global _engine, _session_factory

    _engine = create_async_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        # Verify a connection before handing it out. Without this, a connection
        # dropped by a restarted database or an idle-timeout proxy surfaces as a
        # random failed request rather than being transparently replaced.
        pool_pre_ping=True,
        pool_recycle=3600,
        echo=False,
    )
    _session_factory = async_sessionmaker(
        _engine,
        class_=AsyncSession,
        expire_on_commit=False,  # keep attributes readable after commit
        autoflush=False,
    )
    logger.info(
        "database engine initialised",
        host=settings.postgres_host,
        database=settings.postgres_db,
        pool_size=settings.db_pool_size,
    )
    return _engine


async def dispose_engine() -> None:
    """Close all pooled connections. Called at shutdown."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        logger.info("database engine disposed")
    _engine = None
    _session_factory = None


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding a transactional session.

    Commits on success, rolls back on any exception. Routes therefore never
    manage transactions by hand, which is what prevents a half-written request
    from being committed by an unrelated later call.
    """
    if _session_factory is None:
        raise RuntimeError("database not initialised; call init_engine() at startup")

    async with _session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


SessionDep = Depends(get_session)
AsyncSessionDep = Annotated[AsyncSession, Depends(get_session)]
