"""Shrink a large six-hourly groundwater CSV to one value per station per season.

Usage: python -m scripts.shrink_telangana "C:\\path\\to\\big_file.csv"
"""
import re
import sys

import pandas as pd

from config.settings import MISSING_SENTINELS, settings

# First match wins; headers are compared as lowercase letters/digits only.
WANTED = {
    "station_id": ("stationcode", "stationid"),
    "station_name": ("stationname", "station"),
    "village": ("village",),
    "state": ("statename", "state"),
    "district": ("districtname", "district"),
    "block": ("mandal", "tehsil", "block", "taluk"),
    "time": ("dataacquisitiontime", "datatime", "datetime", "timestamp", "date", "time"),
    "level": ("groundwaterlevel", "waterlevel", "gwl", "datavalue", "level", "value"),
}
SEASON_MONTH = {1: 1, 2: 1, 3: 5, 4: 5, 5: 5, 6: 5, 7: 8, 8: 8, 9: 8, 10: 11, 11: 11, 12: 11}


def find_columns(headers: list[str]) -> dict[str, str]:
    keys = {h: re.sub(r"[^a-z0-9]", "", h.lower()) for h in headers}
    found: dict[str, str] = {}
    for name, options in WANTED.items():
        for option in options:
            match = next((h for h, k in keys.items() if option in k and h not in found.values()), None)
            if match:
                found[name] = match
                break
    return found


def main(path: str) -> int:
    headers = list(pd.read_csv(path, nrows=0, encoding_errors="replace").columns)
    cols = find_columns(headers)
    missing = [c for c in ("district", "time", "level") if c not in cols]
    if missing or not {"station_id", "station_name", "village"} & set(cols):
        print("Could not recognise the columns. Send this line to Claude:\n", headers)
        return 1
    print("Using columns:", cols)
    parts = []
    reader = pd.read_csv(path, usecols=list(cols.values()), chunksize=200_000,
                         dtype=str, encoding_errors="replace")
    for i, chunk in enumerate(reader, 1):
        c = chunk.rename(columns={v: k for k, v in cols.items()})
        text = c["time"].str.strip()
        iso = bool(re.match(r"\d{4}-", str(text.dropna().iloc[0]))) if text.notna().any() else True
        when = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=not iso)
        level = pd.to_numeric(c["level"], errors="coerce")
        level = level.mask(level.isin(MISSING_SENTINELS) | (level.abs() > 500))
        c = c.assign(level=level, year=when.dt.year, month=when.dt.month.map(SEASON_MONTH))
        c = c.dropna(subset=["level", "year", "month", "district"])
        name = c["village"] if "village" in c else c["station_name"]
        c["station_name"] = name.fillna(c.get("station_name", name))
        c["station_id"] = c["station_id"] if "station_id" in c else c["district"] + "|" + c["station_name"]
        c["state"] = c["state"] if "state" in c else "Telangana"
        c["block"] = c["block"] if "block" in c else "Unknown"
        keys = ["station_id", "station_name", "state", "district", "block", "year", "month"]
        parts.append(c.fillna({k: "Unknown" for k in keys[:5]})
                     .groupby(keys)["level"].agg(["sum", "count"]))
        print(f"  read {i * 200_000:,} rows...")
    total = pd.concat(parts).groupby(level=list(range(7))).sum()
    out = (total["sum"] / total["count"]).rename("gw_level_mbgl").reset_index()
    if out["gw_level_mbgl"].median() < 0:
        out["gw_level_mbgl"] *= -1
        print("Note: levels were stored as negative numbers; converted to depth.")
    out["gw_level_mbgl"] = out["gw_level_mbgl"].round(2)
    out["obs_date"] = (out.year.astype(int).astype(str) + "-"
                       + out.month.astype(int).astype(str).str.zfill(2) + "-01")
    out["data_source"] = "NWDP Telangana telemetry (seasonal mean)"
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    target = settings.processed_dir / "real_groundwater.csv"
    out.drop(columns=["year", "month"]).to_csv(target, index=False)
    print(f"Done: {len(out):,} rows, {out.station_id.nunique()} stations, "
          f"{out.district.nunique()} districts -> {target}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
