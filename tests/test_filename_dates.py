from datetime import datetime
from pathlib import Path

from faceflock.filename_dates import parse_date_from_filename


def test_parse_yyyymmdd_in_stem():
    p = Path("IMG_20240214_120000.jpg")
    dt = parse_date_from_filename(p)
    assert isinstance(dt, datetime)
    assert dt.year == 2024 and dt.month == 2 and dt.day == 14


def test_parse_fallback_none_for_random_name():
    p = Path("DSC0001.jpg")
    assert parse_date_from_filename(p) is None
