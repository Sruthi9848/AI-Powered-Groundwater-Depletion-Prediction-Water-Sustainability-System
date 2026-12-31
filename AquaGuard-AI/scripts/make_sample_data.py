"""SYNTHETIC demonstration data for testing the software. Not real measurements."""
import numpy as np
import pandas as pd

from config.settings import SYNTHETIC_TAG, settings


def main() -> None:
    rng = np.random.default_rng(settings.random_seed)
    months = pd.date_range("2008-01-01", "2024-12-01", freq="MS")
    observed = months[months.month.isin([1, 5, 8, 11])]
    gw_rows, env_rows = [], []
    # (district, extra deepening per season, base depth)
    for d, (trend, base) in enumerate([(-0.02, 10), (0.03, 11), (0.09, 12), (0.17, 17)]):
        district = f"Example Area {d + 1}"
        wet = months.month.isin([6, 7, 8, 9])
        yearly = dict(zip(range(2008, 2025), rng.uniform(0.6, 1.4, 17)))
        rain = np.array([rng.gamma(6, 30) * yearly[m.year] if w else rng.gamma(1, 12)
                         for m, w in zip(months, wet)])
        env_rows += [("Example State", district, m.date(), round(float(r), 1), SYNTHETIC_TAG)
                     for m, r in zip(months, rain)]
        monthly = pd.Series(rain, index=months)
        for s in range(5):
            level = base + s
            well_trend = trend * rng.uniform(0.6, 1.4)
            for i, date in enumerate(observed):
                recent = monthly[(monthly.index >= date - pd.DateOffset(months=5))
                                 & (monthly.index < date)].sum()
                season = {1: -0.3, 5: 1.5, 8: -0.6, 11: -1.2}[date.month]
                level += well_trend - 0.0008 * (recent - 350) + rng.normal(0, 0.1)
                gw_rows.append((f"WELL-{d}{s}", f"Example Place {d + 1}-{s + 1}", "Example State", district,
                                f"Example Town {d + 1}{'A' if s < 3 else 'B'}",
                                date.date(), round(float(level + season + rng.normal(0, 0.2)), 2),
                                SYNTHETIC_TAG))
    settings.sample_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(gw_rows, columns=["station_id", "station_name", "state", "district", "block",
                                   "obs_date",
                                   "gw_level_mbgl", "data_source"]).to_csv(
        settings.sample_dir / "SYNTHETIC_groundwater.csv", index=False)
    pd.DataFrame(env_rows, columns=["state", "district", "obs_date", "rainfall_mm",
                                    "data_source"]).to_csv(
        settings.sample_dir / "SYNTHETIC_environment.csv", index=False)
    print(f"Wrote {len(gw_rows)} groundwater and {len(env_rows)} rainfall rows (SYNTHETIC).")


if __name__ == "__main__":
    main()
