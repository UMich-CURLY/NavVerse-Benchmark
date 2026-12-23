import json

import pytest

from scripts.score_benchmark500 import REFERENCE, episode_spl, score


def records(lengths, **changes):
    return [{"episode_label": label, "instruction_type": "target", "target_type": "obj" if i % 2 else "place",
             "success": 0.0, "oracle_success": 0.0, "path_length": 1.0, **changes}
            for i, label in enumerate(lengths)]


def test_episode_spl():
    assert episode_spl(1, 4.0, 8.0) == 0.5
    assert episode_spl(1, 4.0, 2.0) == 1.0
    assert episode_spl(0, None, 8.0) == 0.0
    with pytest.raises(ValueError):
        episode_spl(1, None, 8.0)


def test_reference_covers_benchmark500():
    lengths = json.loads(REFERENCE.read_text())["lengths_m"]
    assert set(lengths) == set((REFERENCE.parent / "benchmark500_set.txt").read_text().split())
    assert [label for label, row in lengths.items() if not row["target"]] == ["grCommercial_scene1_5"]
    assert sum(row["vln"] is None for row in lengths.values()) == 3


def test_incomplete_or_duplicate_runs_are_rejected():
    lengths = json.loads(REFERENCE.read_text())["lengths_m"]
    complete = records(lengths)
    assert score(complete, lengths)[1]["all"] == {"episodes": 500, "SR": 0.0, "OSR": 0.0, "SPL": 0.0}
    for bad in (complete[:-1], complete + complete[:1]):
        with pytest.raises(ValueError):
            score(bad, lengths)
