"""Tests for the paper table's cell rules: a config's skip/language wins over a stray log."""

from __future__ import annotations

import pandas as pd
import pytest

from projects.baselines.latex_table import Coverage, paper_table


def _body(table: str) -> str:
    """The table without its caption, which mentions ``n/a`` by design."""
    return "\n".join(line for line in table.splitlines() if not line.startswith("\\caption"))


def _frame(slice_name="asr-voxpopuli-pl", dataset_id="voxpopuli-pl", model="vox"):
    return pd.DataFrame(
        [
            {
                "model": model,
                "benchmark": "voxpopuli-test",
                "slice": slice_name,
                "dataset_id": dataset_id,
                "lang": "pl",
                "task": "asr",
            }
        ]
    )


def _coverage(languages=None, skip=None, lang="pl"):
    model = {"name": "vox"}
    if languages is not None:
        model["languages"] = languages
    if skip is not None:
        model["skip"] = skip
    return Coverage(
        {
            "skip": [],
            "models": [model],
            "benchmarks": [
                {"name": "voxpopuli-test", "slices": [{"task": "asr", "dataset_id": "voxpopuli-pl", "lang": lang}]}
            ],
        }
    )


def test_a_value_for_an_unsupported_language_is_n_a_not_a_number():
    """Voxtral transcribed Polish, but Polish is not one of its declared languages."""
    table = paper_table(_frame(), {("vox", "voxpopuli-test", "asr-voxpopuli-pl"): 0.10}, _coverage(languages=["en", "de"]))
    assert "n/a" in _body(table)
    assert "10.0" not in table


def test_a_value_for_a_slice_the_config_skips_is_n_a():
    table = paper_table(_frame(), {("vox", "voxpopuli-test", "asr-voxpopuli-pl"): 0.10}, _coverage(skip=["voxpopuli-test"]))
    assert "n/a" in _body(table)
    assert "10.0" not in table


def test_a_supported_slice_keeps_its_number_and_a_missing_one_stays_pending():
    table = paper_table(_frame(), {("vox", "voxpopuli-test", "asr-voxpopuli-pl"): 0.10}, _coverage(languages=["pl"]))
    assert "10.0" in table
    assert "--" not in table.split("Language / direction")[1]

    empty = paper_table(_frame(), {}, _coverage(languages=["pl"]))
    assert "--" in _body(empty) and "n/a" not in _body(empty)


def test_without_a_config_nothing_is_marked_n_a():
    table = paper_table(_frame(), {("vox", "voxpopuli-test", "asr-voxpopuli-pl"): 0.10}, None)
    assert "10.0" in table and "n/a" not in _body(table)


@pytest.mark.parametrize(("value", "expected"), [(0.10, "10.0"), (0.005, "0.5")])
def test_wer_is_rendered_as_a_percentage(value, expected):
    table = paper_table(_frame(), {("vox", "voxpopuli-test", "asr-voxpopuli-pl"): value}, None)
    assert expected in table
