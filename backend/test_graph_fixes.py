"""Places in the graph that were found sending a student the wrong way.

Each was found by testing as a student on 2026-11-26. These hold them fixed.
"""

import json
import pathlib

from graph import SKILLS


def test_binomial_coefficients_is_about_using_them():
    """Asked "which formula gives it", a student who uses nCr or Pascal's
    triangle says "I don't know" and is walked down for nothing."""
    skill = SKILLS["binomial_coefficients"]
    assert skill.kind == "procedure"
    assert "which formula" in skill.probe and "must not ask" in skill.probe


def test_under_binomial_coefficients_is_pascals_triangle_not_fractions():
    needs = SKILLS["binomial_coefficients"].needs
    assert list(needs) == ["pascal_triangle"]
    assert list(SKILLS["pascal_triangle"].needs) == []


def test_factorials_were_left_out_on_purpose():
    """A student using nCr or the triangle never touches them."""
    assert not any("factorial" in s.id for s in SKILLS.values())


def test_a_frequency_table_does_not_need_algebra():
    assert "multiply_terms" not in SKILLS["multiply_by_frequency"].needs


def test_clearing_a_surd_does_not_need_algebraic_fractions():
    needs = SKILLS["rationalise_denominator"].needs
    assert "algebraic_fractions" not in needs
    assert "equivalent_fractions" in needs


NUMBER_SKILLS = ["fractions_arith", "common_denominator", "equivalent_fractions",
                 "reciprocal", "add_subtract_fractions", "combine_over_common_denominator",
                 "multiply_divide_fractions", "fraction_of_amount", "multiply_by_frequency"]


def test_plain_number_skills_say_so_to_the_question_writer():
    """Without it, "Finding a common denominator" was written as 3/(2x) and
    5/(3x) - algebraic fractions, harder than the skill above it."""
    for skill_id in NUMBER_SKILLS:
        assert "no letters" in SKILLS[skill_id].probe, skill_id


def test_the_questions_that_tested_wording_are_off_the_shelf():
    shelf = pathlib.Path(__file__).resolve().parent.parent / "data" / "question_bank.jsonl"
    live = [json.loads(line) for line in shelf.read_text(encoding="utf-8").splitlines()
            if line.strip() and not json.loads(line)["retired"]]
    recall = [r["question"] for r in live if r["skill_id"] == "binomial_coefficients"
              and "formula" in r["question"].lower()]
    assert recall == []


def test_negative_and_fractional_powers_have_their_own_coefficients():
    """Pascal's triangle and nCr only work for whole powers, so a student
    stuck on (1 + x)^(-2) is checked on the n(n - 1)/2 pattern instead."""
    needs = SKILLS["expand_binomial_fractional"].needs
    assert "binomial_coefficients_any_power" in needs
    assert "binomial_coefficients" not in needs


def test_approximating_does_not_need_coefficients():
    """Every approximation question prints the expansion for the student."""
    needs = SKILLS["binomial_approximation"].needs
    assert "binomial_coefficients" not in needs
    assert "binomial_coefficients_any_power" not in needs


def test_midpoint_is_its_own_skill_resting_on_adding_and_halving():
    """A midpoint question was walked toward surds and substitution, and
    nothing tested halving an odd total to a .5."""
    needs = SKILLS["midpoint"].needs
    assert set(needs) == {"coordinates", "negatives", "halve_a_number"}
    assert "surds" not in needs


def test_distance_rests_on_pythagoras():
    needs = SKILLS["midpoint_and_distance"].needs
    assert "pythagoras" in needs
    assert "substitute_expr" not in needs and "fractions_arith" not in needs


def test_coordinates_is_not_the_bottom():
    """Failing it twice ended the walk with nothing below checked."""
    assert "negatives" in SKILLS["coordinates"].needs


def _walk(entry, holds):
    import walk
    from walk import SkillResult
    asked = []

    def check(skill):
        asked.append(skill.id)
        return SkillResult(skill_id=skill.id, held=skill.id in holds, asked=True)

    return asked, walk.diagnose(entry, check=check)


def test_failing_coordinates_twice_now_looks_underneath():
    """The walk from the test, now: coordinates fails, and instead of being
    named it is looked under - negatives, asked twice before it is named."""
    asked, diagnosis = _walk("midpoint", holds={"halve_a_number", "place_value"})
    at = asked.index("coordinates")
    assert asked[at:] == ["coordinates", "negatives", "negatives"]
    assert diagnosis.root_gaps == ["negatives"]


def test_a_student_who_can_read_points_is_asked_about_halving():
    asked, diagnosis = _walk(
        "midpoint", holds={"coordinates", "negatives", "place_value"})
    assert asked.count("halve_a_number") == 2
    assert "surds" not in asked
    assert diagnosis.root_gaps == ["halve_a_number"]


def _below(skill_id, seen=None):
    seen = set() if seen is None else seen
    for need in SKILLS[skill_id].needs:
        if need not in seen:
            seen.add(need)
            _below(need, seen)
    return seen


def test_roots_and_powers_never_rest_on_algebraic_fractions():
    """Simplifying roots and using index laws need number fractions - a
    reciprocal, a fraction as a number - never algebraic ones, which are a
    separate and harder topic. Resting on them sends a walk up, not down."""
    for skill_id in ("simplify_index_expression", "rewrite_index_form", "index_laws",
                     "evaluate_index", "surds", "rationalise_denominator"):
        assert "algebraic_fractions" not in _below(skill_id), skill_id


def test_checking_the_solving_never_needs_a_fraction_answer():
    """A student who can solve but cannot handle 7/3 would be blamed for the
    solving, so these skills' questions all have whole-number answers."""
    import re
    solving = {"solve_linear", "solve_both_sides", "solve_with_brackets", "form_and_solve"}
    shelf = pathlib.Path(__file__).resolve().parent.parent / "data" / "question_bank.jsonl"
    fractional = []
    for line in shelf.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["skill_id"] in solving and not r.get("retired"):
            if re.search(r"\d\s*/\s*\d|\d\.\d", r["correct_option"]):
                fractional.append(r["question"])
    assert not fractional
    for skill_id in solving:
        assert "whole number" in SKILLS[skill_id].probe


def test_surds_is_simplifying_resting_on_squares_and_factor_pairs():
    """Was "convert between root and index form" on index laws - the same
    thing as rewriting in index form. sqrt(12) = 2sqrt(3) needs square numbers."""
    assert set(SKILLS["surds"].needs) == {"squares_and_roots", "factor_pairs"}
    assert "index_laws" not in _below("surds")


def test_spotting_what_to_rewrite_sits_beside_rewriting_not_under_it():
    top = SKILLS["simplify_index_expression"].needs
    assert "recognise_index_form" in top and "rewrite_index_form" in top
    assert "recognise_index_form" not in SKILLS["rewrite_index_form"].needs
    assert "surds" not in SKILLS["rewrite_index_form"].needs


def test_the_roots_and_powers_chain_is_six_links():
    asked, diagnosis = _walk("simplify_index_expression", holds=set())
    assert len(diagnosis.chains[0]) - 1 == 6


def test_index_laws_are_three_skills():
    """Split on 2026-12-12 so a student stuck on x^3 * x^2 is not walked into
    fractions, and one stuck on 2^(-3) is not walked into fractional powers."""
    assert set(SKILLS["index_laws_whole"].needs) == {"index_notation", "multiply_terms"}
    assert set(SKILLS["index_laws_negative"].needs) == {
        "index_laws_whole", "negatives", "reciprocal"}
    assert set(SKILLS["index_laws"].needs) == {"index_laws_whole", "fractions_arith"}
    assert "fractions_arith" not in _below("index_laws_whole")


def test_standard_form_uses_negative_powers_not_fractional():
    needs = SKILLS["standard_form_multiply_divide"].needs
    assert "index_laws_negative" in needs and "index_laws" not in needs


def test_validity_rests_on_modulus_and_inequalities_not_index_laws():
    needs = SKILLS["binomial_validity"].needs
    assert set(needs) == {"modulus_meaning", "solve_linear_inequality"}


def test_no_index_law_question_asks_for_a_definition():
    shelf = pathlib.Path(__file__).resolve().parent.parent / "data" / "question_bank.jsonl"
    for line in shelf.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["skill_id"].startswith("index_laws") and not r.get("retired"):
            assert "correctly states" not in r["question"], r["question"]


def test_statistics_and_probability_are_not_walked_into_fraction_arithmetic():
    """Approved 2026-12-13: none of these does any adding, multiplying or
    dividing of fractions, so a walk from them must not go there directly."""
    for skill_id, instead in (
            ("probability_of_an_event", "equivalent_fractions"),
            ("probability_from_data", "equivalent_fractions"),
            ("median_of_a_list", "halve_a_number"),
            ("mean_of_a_list", "divide_to_decimal"),
            ("mean_from_frequency_table", "divide_to_decimal")):
        needs = SKILLS[skill_id].needs
        assert "fractions_arith" not in needs and instead in needs, skill_id


def test_ordering_a_list_is_decimals_and_negatives_only():
    assert set(SKILLS["order_a_list"].needs) == {"place_value", "negatives"}
    shelf = pathlib.Path(__file__).resolve().parent.parent / "data" / "question_bank.jsonl"
    for line in shelf.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["skill_id"] == "order_a_list" and not r.get("retired"):
            assert "/" not in r["question"] and "%" not in r["question"], r["question"]


def test_fraction_to_decimal_is_top_divided_by_bottom():
    needs = SKILLS["fraction_to_decimal"].needs
    assert "fraction_meaning" in needs and "divide_to_decimal" in needs
