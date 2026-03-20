from __future__ import annotations

from pydantic import BaseModel, Field


class AppRecord(BaseModel):
    trackName: str
    overview: str | None = None
    features: str | list[str] | None = None
    description: str | None = None
    screenshotUrls: str | list[str] | None = None


class SubNiche(BaseModel):
    sub_niche_name: str = Field(min_length=2)
    sub_niche_description: str = Field(min_length=10)
    competitors: list[str] = Field(default_factory=list, min_length=1)


class OutputBundle(BaseModel):
    items: list[SubNiche]

