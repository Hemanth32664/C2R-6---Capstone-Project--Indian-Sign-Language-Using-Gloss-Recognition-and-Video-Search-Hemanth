"""Request / response models (Pydantic v2)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ConsentIn(BaseModel):
    purpose: Literal["recognition", "search", "research"] = "recognition"
    store_video: bool = False
    store_landmarks: bool = False
    allow_research_use: bool = False
    agreed: bool = Field(..., description="Must be true: the user has read and accepted the consent text")


class ConsentOut(BaseModel):
    consent_id: str
    purpose: str
    store_video: bool
    store_landmarks: bool
    allow_research_use: bool


class TranslateIn(BaseModel):
    glosses: list[str] = Field(..., min_length=1, max_length=64)
    target_language: Literal["en", "hi", "te", "ta", "kn"] = "en"


class SearchIn(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    top_k: int = Field(10, ge=1, le=50)
    mode: Literal["hybrid", "keyword", "semantic"] = "hybrid"


class LandmarksIn(BaseModel):
    """Landmarks computed on the client (e.g. MediaPipe in the browser): frames x 75 x 3."""
    consent_id: str
    landmarks: list[list[list[float]]] = Field(..., min_length=4, max_length=300)
    session_id: str | None = None


class ReviewIn(BaseModel):
    action: Literal["accept", "correct", "reject"]
    corrected_gloss: str | None = None
    reviewer: str = Field(..., min_length=1, max_length=64)
    comment: str | None = Field(None, max_length=1000)
