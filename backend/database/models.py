"""Database tables.

Library tables (datasets, signers, videos, glosses, video_segments, embeddings, model_versions) are
filled from the unified metadata layer by scripts/load_metadata_to_db.py.
Operational tables (consents, user_uploads, predictions, reviews, search_history) are written by the API.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return uuid.uuid4().hex


# ----------------------------------------------------------------------------- library
class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_url: Mapped[str | None] = mapped_column(Text)
    license: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)


class Signer(Base):
    __tablename__ = "signers"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id"))


class Gloss(Base):
    __tablename__ = "glosses"
    gloss: Mapped[str] = mapped_column(String(128), primary_key=True)
    english: Mapped[str | None] = mapped_column(String(256))
    hindi: Mapped[str | None] = mapped_column(String(256))
    telugu: Mapped[str | None] = mapped_column(String(256))
    tamil: Mapped[str | None] = mapped_column(String(256))
    kannada: Mapped[str | None] = mapped_column(String(256))
    category: Mapped[str | None] = mapped_column(String(128))
    description: Mapped[str | None] = mapped_column(Text)


class Video(Base):
    __tablename__ = "videos"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id"))
    filename: Mapped[str | None] = mapped_column(Text)
    title: Mapped[str | None] = mapped_column(String(256))
    path: Mapped[str | None] = mapped_column(Text)
    duration: Mapped[float | None] = mapped_column(Float)
    fps: Mapped[float | None] = mapped_column(Float)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    signer_id: Mapped[str | None] = mapped_column(String(64))
    split: Mapped[str | None] = mapped_column(String(16))
    license: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    segments: Mapped[list["VideoSegment"]] = relationship(back_populates="video", cascade="all, delete-orphan")


class VideoSegment(Base):
    __tablename__ = "video_segments"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"))
    gloss: Mapped[str] = mapped_column(String(128), index=True)
    start_time: Mapped[float] = mapped_column(Float, default=0.0)
    end_time: Mapped[float | None] = mapped_column(Float)
    confidence: Mapped[float | None] = mapped_column(Float)
    annotation_source: Mapped[str | None] = mapped_column(String(64))
    video: Mapped[Video] = relationship(back_populates="segments")


class Embedding(Base):
    __tablename__ = "embeddings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_segment_id: Mapped[str] = mapped_column(ForeignKey("video_segments.id"))
    embedding_model: Mapped[str] = mapped_column(String(128))
    vector_index_id: Mapped[int] = mapped_column(Integer)
    dimension: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    model: Mapped[str] = mapped_column(String(64))
    metrics: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


# ----------------------------------------------------------------------------- operational
class Consent(Base):
    """Consent is recorded BEFORE any upload is processed (negative test NT-3)."""
    __tablename__ = "consents"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    purpose: Mapped[str] = mapped_column(String(64))          # recognition | search | research
    store_video: Mapped[bool] = mapped_column(Boolean, default=False)
    store_landmarks: Mapped[bool] = mapped_column(Boolean, default=False)
    allow_research_use: Mapped[bool] = mapped_column(Boolean, default=False)
    consent_text_version: Mapped[str] = mapped_column(String(16), default="v1")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    withdrawn_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class UserUpload(Base):
    __tablename__ = "user_uploads"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    consent_id: Mapped[str] = mapped_column(ForeignKey("consents.id"))
    video_path: Mapped[str | None] = mapped_column(Text)      # only kept if consent.store_video
    landmark_path: Mapped[str | None] = mapped_column(Text)   # only kept if consent.store_landmarks
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    consent_id: Mapped[str | None] = mapped_column(ForeignKey("consents.id"))
    upload_id: Mapped[str | None] = mapped_column(ForeignKey("user_uploads.id"))
    kind: Mapped[str] = mapped_column(String(32))              # recognize | live | landmarks
    gloss: Mapped[str | None] = mapped_column(String(128))
    confidence: Mapped[float | None] = mapped_column(Float)
    top_k: Mapped[list | None] = mapped_column(JSON)
    abstained: Mapped[bool] = mapped_column(Boolean, default=False)
    model: Mapped[str | None] = mapped_column(String(128))
    degraded: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    review_status: Mapped[str] = mapped_column(String(16), default="pending")  # pending|accepted|corrected|rejected
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Review(Base):
    __tablename__ = "reviews"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[str] = mapped_column(ForeignKey("predictions.id"))
    reviewer: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(16))           # accept | correct | reject
    corrected_gloss: Mapped[str | None] = mapped_column(String(128))
    comment: Mapped[str | None] = mapped_column(Text)
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class SearchHistory(Base):
    __tablename__ = "search_history"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(String(16))
    n_results: Mapped[int] = mapped_column(Integer)
    top_gloss: Mapped[str | None] = mapped_column(String(128))
    latency_ms: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


# ----------------------------------------------------------------------------- accounts
class User(Base):
    """A login. role: 'user' (recognise, record, add custom words) or 'admin' (also train, review, manage)."""
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    username: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    display_name: Mapped[str | None] = mapped_column(String(80))
    password_hash: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(16), default="user")
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AuthSession(Base):
    """Login session. Only a SHA-256 hash of the cookie token is stored."""
    __tablename__ = "auth_sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
