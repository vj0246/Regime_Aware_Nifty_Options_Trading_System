from datetime import date
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from nifty_regime.config import DEFAULT_SETTINGS_PATH, REPO_ROOT, load_settings


def _write_variant(tmp_path: Path, mutate) -> Path:
    raw = yaml.safe_load(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))
    mutate(raw)
    out = tmp_path / "settings.yaml"
    out.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return out


def test_repo_settings_match_preregistered_windows():
    s = load_settings()
    assert s.evaluation.oos_start == date(2008, 7, 1)
    assert s.evaluation.holdout_start == date(2025, 1, 1)
    assert s.evaluation.refit_months == (1, 7)
    assert s.paths.data_root == REPO_ROOT / "data"


def test_unknown_key_is_rejected(tmp_path):
    path = _write_variant(tmp_path, lambda r: r["scraper"].update(max_retrys=3))
    with pytest.raises(ValidationError, match="max_retrys"):
        load_settings(path)


def test_inverted_date_range_is_rejected(tmp_path):
    def invert(r):
        r["ranges"]["nse_index_close"] = {"start": date(2026, 1, 1), "end": date(2000, 1, 1)}

    with pytest.raises(ValidationError, match="is after end"):
        load_settings(_write_variant(tmp_path, invert))


def test_evaluation_outside_options_data_is_rejected(tmp_path):
    path = _write_variant(tmp_path, lambda r: r["evaluation"].update(end=date(2030, 1, 1)))
    with pytest.raises(ValidationError, match="inside ranges.fo_bhavcopy"):
        load_settings(path)
