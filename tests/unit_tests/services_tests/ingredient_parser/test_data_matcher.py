"""Tests for DataMatcher — covers both the static find_match algorithm and
the find_food_match / find_unit_match wrappers the parsers actually call.
No DB session required; alias maps are injected directly to bypass repos."""

from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import BaseModel

from mealie.db.models.recipe.ingredient import IngredientFoodModel
from mealie.schema.recipe.recipe_ingredient import (
    CreateIngredientFood,
    CreateIngredientUnit,
    IngredientFood,
    IngredientUnit,
)
from mealie.services.parser_services._base import DataMatcher


class FakeFood(BaseModel):
    name: str


def _store(*names: str) -> dict[str, FakeFood]:
    """Build a store_map keyed by the same normalize function the runtime uses."""
    return {IngredientFoodModel.normalize(n): FakeFood(name=n) for n in names}


def _name(food: FakeFood | None) -> str | None:
    return food.name if food else None


def _matcher(
    foods: dict[str, IngredientFood] | None = None,
    units: dict[str, IngredientUnit] | None = None,
    enable_token_subset: bool = True,
) -> DataMatcher:
    """Construct a DataMatcher with alias maps pre-populated, bypassing repos.

    Defaults to enable_token_subset=True because the wrapper tests target the
    OpenAI parser's behavior — the only parser that opts in to subset matching.
    """
    dm = DataMatcher.__new__(DataMatcher)
    dm.repos = None  # type: ignore[assignment]
    dm._food_fuzzy_match_threshold = 85
    dm._unit_fuzzy_match_threshold = 70
    dm._enable_token_subset = enable_token_subset
    dm._foods_by_id = None
    dm._units_by_id = None
    dm._foods_by_alias = foods
    dm._units_by_alias = units
    return dm


def _food(name: str) -> IngredientFood:
    return IngredientFood(id=uuid4(), name=name)


def _unit(name: str) -> IngredientUnit:
    return IngredientUnit(id=uuid4(), name=name)


def _food_aliases(*names: str) -> dict[str, IngredientFood]:
    return {IngredientFoodModel.normalize(n): _food(n) for n in names}


def _unit_aliases(*names: str) -> dict[str, IngredientUnit]:
    return {IngredientFoodModel.normalize(n): _unit(n) for n in names}


# ----- Exact / legacy paths (must keep working regardless of flag) -----------


def test_exact_literal_match():
    store = _store("basil", "garlic", "olive oil")
    assert _name(DataMatcher.find_match("basil", store_map=store, fuzzy_match_threshold=85)) == "basil"


def test_exact_compound_match():
    store = _store("olive oil", "vegetable oil")
    assert _name(DataMatcher.find_match("olive oil", store_map=store, fuzzy_match_threshold=85)) == "olive oil"


def test_typo_falls_back_to_fuzzy():
    store = _store("potato", "carrot")
    assert _name(DataMatcher.find_match("potatos", store_map=store, fuzzy_match_threshold=85)) == "potato"


def test_no_match_returns_none():
    store = _store("basil", "garlic")
    assert DataMatcher.find_match("water", store_map=store, fuzzy_match_threshold=85) is None


# ----- Default-off contract: brute/NLP semantics must be preserved -----------


def test_subset_path_disabled_by_default():
    """Without enable_token_subset, "yellow onion" must NOT collapse onto
    "onion" — that would silently change brute/NLP behavior, which already
    strip descriptors upstream of the matcher."""
    store = _store("onion")
    assert DataMatcher.find_match("yellow onion", store_map=store, fuzzy_match_threshold=85) is None


# ----- New behavior: token-subset matching (opt-in) --------------------------


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        ("fresh basil", "basil"),
        ("minced garlic", "garlic"),
        ("large egg", "egg"),
        ("organic milk", "milk"),
        ("chopped onion", "onion"),
        ("boneless chicken breast", "chicken breast"),
        ("extra virgin olive oil", "olive oil"),
        ("organic ground beef", "ground beef"),
    ],
)
def test_descriptor_prefix_matches_db_food(input_text: str, expected: str):
    store = _store(
        "basil",
        "garlic",
        "egg",
        "milk",
        "onion",
        "chicken breast",
        "olive oil",
        "ground beef",
    )
    result = DataMatcher.find_match(
        input_text, store_map=store, fuzzy_match_threshold=85, enable_token_subset=True
    )
    assert _name(result) == expected


def test_subset_prefers_longest_match():
    """If both "oil" and "olive oil" are in the DB, "extra virgin olive oil"
    should match the more specific "olive oil", not "oil"."""
    store = _store("oil", "olive oil")
    result = DataMatcher.find_match(
        "extra virgin olive oil", store_map=store, fuzzy_match_threshold=85, enable_token_subset=True
    )
    assert _name(result) == "olive oil"


# ----- Negative cases: must not introduce false positives --------------------


def test_subset_does_not_match_when_db_entry_extends_input():
    """Input "oil" must NOT match DB entry "olive oil" — that would be
    inventing specificity the user didn't ask for."""
    store = _store("olive oil", "vegetable oil")
    assert (
        DataMatcher.find_match("oil", store_map=store, fuzzy_match_threshold=85, enable_token_subset=True)
        is None
    )


def test_subset_does_not_match_unrelated_food():
    store = _store("basil", "garlic")
    assert (
        DataMatcher.find_match("sugar", store_map=store, fuzzy_match_threshold=85, enable_token_subset=True)
        is None
    )


def test_fuzzy_match_beats_less_specific_subset():
    """When subset gives a 1-token hit but fuzzy gives a more specific
    multi-token hit (e.g., plural drift on an alias), the more specific
    match must win. "green onions" should pick alias "green onion" via
    fuzz, not "onions" → onion via subset."""

    class Scallion(BaseModel):
        name: str = "scallion"

    class Onion(BaseModel):
        name: str = "onion"

    scallion = Scallion()
    onion = Onion()
    # mimics the real alias map: "onions" is a plural alias of onion,
    # "green onion" is an alias of scallion.
    store: dict[str, BaseModel] = {
        "onion": onion,
        "onions": onion,
        "scallion": scallion,
        "green onion": scallion,
    }
    result = DataMatcher.find_match(
        "green onions", store_map=store, fuzzy_match_threshold=85, enable_token_subset=True
    )
    assert result is scallion


# ----- Downstream wrappers: find_food_match / find_unit_match ---------------
# The OpenAI parser is the only opt-in caller, so _matcher() defaults to
# enable_token_subset=True. A targeted test below verifies brute/NLP get the
# legacy behavior when the flag is off.


def test_find_food_match_string_input_uses_subset():
    """String input → normalized → token-subset path matches DB food."""
    dm = _matcher(foods=_food_aliases("basil", "garlic", "chicken breast"))
    result = dm.find_food_match("fresh basil")
    assert result is not None
    assert result.name == "basil"


def test_find_food_match_string_input_descriptor_chain():
    """The motivating case for the PR: stacked descriptors that fuzz.ratio
    used to drop now resolve via subset."""
    dm = _matcher(foods=_food_aliases("chicken breast", "ground beef", "olive oil"))
    for raw, expected in [
        ("boneless skinless chicken breast", "chicken breast"),
        ("organic ground beef", "ground beef"),
        ("extra-virgin olive oil", "olive oil"),
    ]:
        result = dm.find_food_match(raw)
        assert result is not None and result.name == expected, raw


def test_find_food_match_create_schema_input():
    """CreateIngredientFood is the type the OpenAI parser passes in."""
    dm = _matcher(foods=_food_aliases("basil"))
    result = dm.find_food_match(CreateIngredientFood(name="fresh basil"))
    assert result is not None and result.name == "basil"


def test_find_food_match_already_matched_passthrough():
    """An already-resolved IngredientFood should be returned as-is without
    re-running the matcher. Belt-and-suspenders against accidental rematching
    after the matcher change."""
    pre_matched = _food("garlic")
    dm = _matcher(foods=_food_aliases("basil"))  # garlic deliberately absent
    result = dm.find_food_match(pre_matched)
    assert result is pre_matched


def test_find_food_match_no_match_returns_none():
    dm = _matcher(foods=_food_aliases("basil", "garlic"))
    assert dm.find_food_match("sugar") is None


def test_find_food_match_normalizes_punctuation():
    """Input "Extra-Virgin Olive Oil!" must normalize to "extra virgin olive oil"
    and hit the subset path against DB entry "olive oil"."""
    dm = _matcher(foods=_food_aliases("olive oil"))
    result = dm.find_food_match("Extra-Virgin Olive Oil!")
    assert result is not None and result.name == "olive oil"


def test_find_food_match_subset_disabled_keeps_legacy_behavior():
    """When subset is off (brute/NLP default), "yellow onion" → "onion" must
    not happen. Guards against the matcher silently changing behavior for
    the legacy parsers."""
    dm = _matcher(foods=_food_aliases("onion"), enable_token_subset=False)
    assert dm.find_food_match("yellow onion") is None


def test_find_unit_match_string_input():
    dm = _matcher(units=_unit_aliases("tablespoon", "teaspoon", "cup"))
    result = dm.find_unit_match("tablespoon")
    assert result is not None and result.name == "tablespoon"


def test_find_unit_match_subset_with_descriptor():
    """Unit threshold is 70 (vs 85 for foods); subset path is identical.
    "heaping tablespoon" should match the "tablespoon" unit."""
    dm = _matcher(units=_unit_aliases("tablespoon", "teaspoon"))
    result = dm.find_unit_match("heaping tablespoon")
    assert result is not None and result.name == "tablespoon"


def test_find_unit_match_create_schema_input():
    dm = _matcher(units=_unit_aliases("cup"))
    result = dm.find_unit_match(CreateIngredientUnit(name="cup"))
    assert result is not None and result.name == "cup"


def test_find_unit_match_already_matched_passthrough():
    pre_matched = _unit("tablespoon")
    dm = _matcher(units=_unit_aliases("teaspoon"))
    result = dm.find_unit_match(pre_matched)
    assert result is pre_matched


def test_find_unit_match_no_match_returns_none():
    dm = _matcher(units=_unit_aliases("cup", "tablespoon"))
    assert dm.find_unit_match("furlong") is None


def test_food_and_unit_wrappers_use_their_own_thresholds():
    """find_food_match must read _food_fuzzy_match_threshold; find_unit_match
    must read _unit_fuzzy_match_threshold. Confirmed by inverting the two
    thresholds to opposite extremes — a single unrelated input then matches
    on the side with threshold 0 and not on the side with threshold 100."""
    dm = _matcher(
        foods=_food_aliases("apple"),
        units=_unit_aliases("apple"),
    )
    dm._food_fuzzy_match_threshold = 0  # any fuzz hit is accepted
    dm._unit_fuzzy_match_threshold = 100  # nothing below 100 is accepted

    # "zebra" has nothing in common with "apple"; fuzz score ≪ 100.
    assert dm.find_food_match("zebra") is not None  # threshold 0 → accept
    assert dm.find_unit_match("zebra") is None  # threshold 100 → reject
