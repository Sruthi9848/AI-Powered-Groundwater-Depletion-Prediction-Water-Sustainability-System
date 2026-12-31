"""Train all models. Usage: python -m scripts.train --groundwater f.csv --environment r.csv"""
import argparse

from config.settings import settings
from src.data.ingestion import assert_not_mixed, load_environment, load_groundwater
from src.data.preprocessing import clean_groundwater
from src.ml.train import train_all


def main() -> None:
    sample = settings.sample_dir
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groundwater", default=sample / "SYNTHETIC_groundwater.csv")
    p.add_argument("--environment", default=sample / "SYNTHETIC_environment.csv")
    p.add_argument("--no-environment", action="store_true")
    a = p.parse_args()
    gw = load_groundwater(a.groundwater)
    env = None if a.no_environment else load_environment(a.environment)
    if env is not None:
        assert_not_mixed(gw, env)
    clean, log = clean_groundwater(gw)
    bundle = train_all(clean, env)
    print(log, bundle.split, sep="\n")
    print(bundle.comparison.round(3).to_string())
    print("Selected on validation:", bundle.best, "| saved:", bundle.save())


if __name__ == "__main__":
    main()
