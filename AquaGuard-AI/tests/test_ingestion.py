import io

import pandas as pd
import pytest

from src.data.ingestion import (DataLoadError, assert_not_mixed, load_environment,
                                load_groundwater, parse_dates, read_table)
from src.data.validation import validate_groundwater


def csv(text: str) -> io.BytesIO:
    return io.BytesIO(text.encode())


HEADER = "State Name,District Name,Station Name,Date,Depth to Water Level (mbgl)\n"


def test_aliases_sentinels_and_dates():
    df = load_groundwater(csv(HEADER + "s,d,w,05/01/2020,4.5\ns,d,w,2020-05-01,-999\n"
                                       "s,d,w,bad,Dry\n"), "a.csv")
    assert df.loc[0, "obs_date"] == pd.Timestamp("2020-01-05")  # day first
    assert df.loc[1, "obs_date"] == pd.Timestamp("2020-05-01")  # ISO untouched
    report = validate_groundwater(df)
    assert (report.invalid_dates, report.unusable_levels) == (1, 2)
    assert df.loc[2, "level_note"] == "Dry"


def test_wide_format_is_melted():
    df = load_groundwater(csv("State,District,Village,May-19,Nov 2019\ns,d,v,8.1,6.2\n"), "w.csv")
    assert sorted(df["obs_date"].dt.strftime("%Y-%m")) == ["2019-05", "2019-11"]


def test_excel_round_trip():
    buffer = io.BytesIO()
    pd.DataFrame({"state": ["s"], "district": ["d"], "station_id": ["1"],
                  "date": [pd.Timestamp("2021-08-01")], "dtwl": [3.0]}).to_excel(buffer, index=False)
    buffer.seek(0)
    assert load_groundwater(buffer, "x.xlsx").loc[0, "gw_level_mbgl"] == 3.0


def test_missing_columns_and_bad_type():
    with pytest.raises(DataLoadError, match="Required columns"):
        load_groundwater(csv("state,district\ns,d\n"), "a.csv")
    with pytest.raises(DataLoadError, match="Unsupported"):
        read_table(csv("x"), "a.pdf")


def test_duplicates_reported_not_removed():
    rows = "s,d,w,2020-01-01,4\ns,d,w,2020-01-01,4\ns,d,w,2020-01-01,5\n"
    df = load_groundwater(csv(HEADER + rows), "a.csv")
    report = validate_groundwater(df)
    assert (len(df), report.exact_duplicates, report.conflicting_duplicates) == (3, 1, 1)


def test_synthetic_cannot_mix_with_real():
    fake = load_environment(csv("state,district,date,rainfall,data_source\n"
                                "s,d,2020-01-01,1,SYNTHETIC_DEMO\n"), "e.csv")
    real = load_environment(csv("state,district,date,rainfall\ns,d,2020-01-01,1\n"), "r.csv")
    assert "tmax_c" not in real.columns
    with pytest.raises(DataLoadError):
        assert_not_mixed(fake, real)


def test_parse_dates_keeps_bad_values_as_nat():
    assert parse_dates(pd.Series(["31/02/2020", None])).isna().all()
