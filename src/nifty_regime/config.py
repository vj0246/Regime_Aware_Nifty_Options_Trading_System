"""Validated, immutable project settings loaded from config/settings.yaml."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = REPO_ROOT / "config" / "settings.yaml"


class _Frozen(BaseModel):
    # extra="forbid" turns a typo in settings.yaml into a startup error instead of a silent default.
    model_config = ConfigDict(frozen=True, extra="forbid")


class DateRange(_Frozen):
    start: date
    end: date

    @model_validator(mode="after")
    def _check_order(self) -> DateRange:
        if self.start > self.end:
            raise ValueError(f"start {self.start} is after end {self.end}")
        return self


class Paths(_Frozen):
    data_root: Path
    logs_root: Path

    @field_validator("data_root", "logs_root", mode="after")
    @classmethod
    def _anchor_to_repo(cls, p: Path) -> Path:
        return p if p.is_absolute() else REPO_ROOT / p


class Ranges(_Frozen):
    fo_bhavcopy: DateRange
    nse_index_close: DateRange
    yahoo_close: DateRange


class Pricing(_Frozen):
    risk_free_rate: float = Field(gt=0, lt=0.25)


class Evaluation(_Frozen):
    oos_start: date
    holdout_start: date
    end: date
    refit_months: tuple[int, ...]

    @model_validator(mode="after")
    def _check_windows(self) -> Evaluation:
        if not self.oos_start < self.holdout_start <= self.end:
            raise ValueError("require oos_start < holdout_start <= end")
        if not self.refit_months or any(not 1 <= m <= 12 for m in self.refit_months):
            raise ValueError("refit_months must be a non-empty list of months 1-12")
        return self


class Scraper(_Frozen):
    min_sleep_s: float = Field(gt=0)
    max_sleep_s: float = Field(gt=0)
    max_retries: int = Field(ge=0)
    timeout_s: float = Field(gt=0)

    @model_validator(mode="after")
    def _check_sleep(self) -> Scraper:
        if self.min_sleep_s > self.max_sleep_s:
            raise ValueError("min_sleep_s must be <= max_sleep_s")
        return self


class Settings(_Frozen):
    paths: Paths
    ranges: Ranges
    pricing: Pricing
    evaluation: Evaluation
    scraper: Scraper

    @model_validator(mode="after")
    def _check_evaluation_inside_options_data(self) -> Settings:
        fo = self.ranges.fo_bhavcopy
        if not (fo.start <= self.evaluation.oos_start and self.evaluation.end <= fo.end):
            raise ValueError("evaluation window must lie inside ranges.fo_bhavcopy")
        return self


def load_settings(path: Path = DEFAULT_SETTINGS_PATH) -> Settings:
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Settings.model_validate(raw)
