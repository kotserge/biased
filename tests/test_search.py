"""The explorer's filter: a regular expression, case ignored, literal when it does not compile."""

from biased.tui.search import matcher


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
