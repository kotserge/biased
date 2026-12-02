"""The format's pure rules: ids, visibility, summaries, states."""

import uuid
from pathlib import Path

from biased.core.ids import new_id
from biased.core.io import Tail
from biased.core.rules import plain_value, summarize, visible
from biased.core.schema import MetricRecord


def test_ids_are_uuid7_sorted_by_time() -> None:
    ids = [new_id() for _ in range(3)]
    assert all(uuid.UUID(value).version == 7 for value in ids)
    assert ids[0][:8] <= ids[-1][:8]


def test_visible_hides_records_past_each_later_resume() -> None:
    records: list[MetricRecord] = [
        {"segment": s, "step": x, "time": 0.0, "values": {}}
        for s, x in [(0, 1), (0, 5), (0, 9), (1, 6), (1, 8), (2, 4)]
    ]
    # Segment 1 resumed from 5, segment 2 from 7: segment 0 keeps <= 5, segment 1 keeps <= 7
    kept = visible(records, [None, 5, 7])
    assert [(r["segment"], r["step"]) for r in kept] == [(0, 1), (0, 5), (1, 6), (2, 4)]


def test_visible_keeps_records_of_unknown_segments() -> None:
    record: MetricRecord = {"segment": 1, "step": 9, "time": 0.0, "values": {}}
    assert visible([record], [None]) == [record]


def test_summary_best_follows_direction_and_skips_none() -> None:
    records: list[MetricRecord] = [
        {"segment": 0, "step": 1, "time": 0.0, "values": {"loss": 2.0, "acc": 0.1}},
        {"segment": 0, "step": 2, "time": 0.0, "values": {"loss": 1.0, "acc": 0.3}},
        {"segment": 0, "step": 3, "time": 0.0, "values": {"loss": None, "acc": 0.2}},
    ]
    summary = summarize(records, {"loss": "min", "acc": "max"})
    assert summary["loss"] == {"last": None, "last_step": 3, "best": 1.0, "best_step": 2}
    assert summary["acc"].get("best") == 0.3


def test_plain_value_maps_non_finite_to_none() -> None:
    assert plain_value(float("nan")) is None
    assert plain_value(True) == 1
    assert plain_value(3) == 3


def test_tail_leaves_a_partial_line(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text('{"a": 1}\n{"a": ')
    tail = Tail(path)
    assert tail.read_records() == [{"a": 1}]
    with path.open("a") as file:
        file.write("2}\n")
    assert tail.read_records() == [{"a": 2}]
