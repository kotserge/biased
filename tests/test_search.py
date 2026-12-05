"""The filters: regular expressions, case ignored, and queries on the fields of runs."""

from biased.sdk.search import Op, matcher, ordered, parse


def test_the_filter_is_a_regex_searched_case_ignored() -> None:
    names = ["train/loss", "advection/loss", "advection/quest_qoi_v", "epoch"]
    assert [n for n in names if matcher("^advection/")(n)] == names[1:3]
    assert [n for n in names if matcher("LOSS$|epoch")(n)] == [
        "train/loss",
        "advection/loss",
        "epoch",
    ]
    assert all(matcher("")(n) for n in names)


def test_a_pattern_that_does_not_compile_is_searched_literally() -> None:
    assert matcher("qoi(")("quest_qoi(v)")
    assert not matcher("qoi(")("quest_qoi_v")


def test_query_words_with_an_operator_are_field_terms() -> None:
    query = parse("config.lr<1e-3 summary.val/loss.best>=0.2 ^base tags!=bad")
    assert [(t.key, t.op, t.value) for t in query.terms] == [
        ("config.lr", Op.LT, "1e-3"),
        ("summary.val/loss.best", Op.GE, "0.2"),
        ("tags", Op.NE, "bad"),
    ]
    assert query.pattern == "^base"
    assert query.sections == {"config", "summary", "tags"}


def test_terms_compare_numbers_as_numbers_and_the_rest_as_text() -> None:
    run = {"id": "r1", "kind": "train", "tags": ["base", "seed"], "note": "", "lr": 3e-4}
    run |= {"state": "finished", "amp": True, "created": "2026-11-02T10:00:00+00:00"}

    def passes(text: str) -> bool:
        return parse(text).matches(run)

    assert passes("lr<1e-3") and not passes("lr>1e-3") and passes("lr=0.0003")
    assert passes("state=FINISHED") and passes("state~fin") and not passes("state!=finished")
    assert passes("amp=true") and passes("created>2026-11") and not passes("created<2026-11")
    # A list passes when an item does; != when none equals
    assert passes("tags=seed") and passes("tags!=bad") and not passes("tags!=base")
    # A missing field fails every term, != included
    assert not passes("batch=1") and not passes("batch!=1")
    # The rest is a regex over the id, kind, tags and note
    assert passes("^tr lr<1") and not passes("^val")


def test_ordered_puts_numbers_then_text_then_the_missing() -> None:
    values = {"a": 2, "b": None, "c": "x", "d": 1.5, "e": "a"}
    assert ordered(values, values.get, descending=False) == ["d", "a", "e", "c", "b"]
    assert ordered(values, values.get, descending=True) == ["a", "d", "c", "e", "b"]
