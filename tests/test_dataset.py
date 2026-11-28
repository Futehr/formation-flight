"""The CSV data layer: generation, loading, validation and the date split."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ffp import airports as AP  # noqa: E402
from ffp import dataset  # noqa: E402
from ffp.synth import generate_dataset  # noqa: E402


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    generate_dataset(tmp_path, n_flights=60, n_days=3, seed=1)
    monkeypatch.setattr(dataset, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dataset, "CONFIG_FILE", tmp_path / "dataset.json")
    yield tmp_path
    AP.set_tables(AP.DEFAULT_AIRPORTS, AP.DEFAULT_AIRCRAFT)


def test_generated_dataset_loads_and_splits(data_dir):
    df = dataset.load_flights()
    assert len(df) == 60 and set(df["direction"]) == {"EU>NA", "NA>EU"}
    tr, cal, ev = dataset.split(df)
    assert (len(tr), len(cal), len(ev)) == (1, 1, 1)
    for col in ("sched", "delay", "burn", "dist", "congestion", "dow", "dep_hour"):
        assert df[col].notna().all()


def test_missing_required_column_is_reported(data_dir):
    f = data_dir / "flights.csv"
    pd.read_csv(f).drop(columns=["dep_delay_min"]).to_csv(f, index=False)
    with pytest.raises(dataset.DataError, match="dep_delay_min"):
        dataset.load_flights()


def test_unknown_airport_is_reported(data_dir):
    f = data_dir / "flights.csv"
    df = pd.read_csv(f)
    df.loc[0, "origin"] = "XXX"
    df.to_csv(f, index=False)
    with pytest.raises(dataset.DataError, match="XXX"):
        dataset.load_flights()


def test_optional_columns_may_be_missing(data_dir):
    f = data_dir / "flights.csv"
    pd.read_csv(f).drop(columns=["weather", "buffer_min", "load_factor", "aircraft"]).to_csv(f, index=False)
    df = dataset.load_flights()
    assert dataset.numeric_features(df) == ["dep_hour", "congestion"]
    assert (df["aircraft"] == "UNKNOWN").all() and df["burn"].notna().all()


def test_explicit_dates_in_config(data_dir):
    dates = sorted(pd.read_csv(data_dir / "flights.csv")["date"].unique())
    (data_dir / "dataset.json").write_text(json.dumps(
        {"eval_dates": [dates[0]], "calibration_dates": [dates[1]]}))
    tr, cal, ev = dataset.split(dataset.load_flights())
    assert ev == [dates[0]] and cal == [dates[1]] and tr == [dates[2]]


def test_within_day_split(tmp_path, monkeypatch):
    generate_dataset(tmp_path, n_flights=100, n_days=1, seed=2)
    monkeypatch.setattr(dataset, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dataset, "CONFIG_FILE", tmp_path / "dataset.json")
    df = dataset.load_flights()
    n = df["part"].value_counts()
    assert dataset.split_mode(df) == "within_day"
    assert (n["train"], n["cal"], n["eval"]) == (60, 20, 20)
    # stratified: every corridor appears in every part
    assert df.groupby("part")["direction"].nunique().min() == 2
    plan = dataset.day(df, df["date"].iloc[0])
    assert len(plan) == 20 and (plan["part"] == "eval").all()
    AP.set_tables(AP.DEFAULT_AIRPORTS, AP.DEFAULT_AIRCRAFT)
