"""Reverse percentages: the walk must find the percentage step that gave way.

A student brought "the price of a bike is reduced by 15%, the sale price is
272, work out the original price" and was told their gap was negative number
arithmetic. The route went through "Doing the same to both sides", which is
about equations and has negatives under it. The bike question has neither.
These pin the replacement: undoing the change, and which amount is the 100%.

No API calls - the walk is replayed with made-up answers.
"""

from graph import SKILLS
from walk import SkillResult, step

ENTRY = "reverse_percentage"


def walk(wrong: set[str]) -> list[str]:
    """Walk a student who gets every skill in `wrong` wrong, twice."""
    answers: list[SkillResult] = []
    while True:
        current = step(ENTRY, answers)
        if current.ask is None:
            return current.diagnosis.root_gaps
        again = any(a.skill_id == current.ask for a in answers)
        answers.append(SkillResult(skill_id=current.ask,
                                   held=current.ask not in wrong,
                                   follow_up=again))


def test_reverse_percentages_no_longer_rests_on_equation_solving():
    assert "inverse_operations" not in SKILLS[ENTRY].needs
    assert "undo_percentage_change" in SKILLS[ENTRY].needs


def test_undoing_rests_on_the_multiplier_and_the_100_percent():
    assert set(SKILLS["undo_percentage_change"].needs) == {
        "multiplier_method", "which_amount_is_100"}


def test_adding_15_percent_back_on_is_traced_to_the_100_percent():
    assert walk({"undo_percentage_change", "which_amount_is_100"}) == [
        "which_amount_is_100"]


def test_not_finding_the_multiplier_is_named_even_when_undoing_holds():
    """The undoing questions hand the student the multiplier, so they can pass
    them without being able to find one. That is why reverse percentages
    still rests on the multiplier directly."""
    assert walk({"multiplier_method"}) == ["multiplier_method"]


def test_only_failing_the_undoing_names_the_undoing():
    assert walk({"undo_percentage_change"}) == ["undo_percentage_change"]


def test_no_route_reaches_negative_numbers():
    every_skill = set(SKILLS) - {ENTRY}
    for wrong in ({"undo_percentage_change"}, every_skill):
        assert "negatives" not in walk(wrong)
