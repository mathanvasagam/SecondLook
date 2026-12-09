"""Rule packs (watch/recipes.py): every instruction is one the code reads as intended."""
from __future__ import annotations

from secondlook.watch import recipes as R
from secondlook.watch import sensitivity as S
from secondlook.watch import temporal as T
from secondlook.watch.plan import is_instruction


def test_every_recipe_rule_is_an_instruction_with_evidence():
    ids = [r.id for r in R.RECIPES]
    assert len(ids) == len(set(ids))
    for rc in R.RECIPES:
        for rule in rc.rules:
            assert is_instruction(rule.instruction), rule.instruction
            assert rule.evidence and rule.why


def test_recipe_conditions_parse_as_meant():
    got = {r.instruction: (T.parse_temporal(r.instruction), S.suggest_tier(r.instruction)) for rc in R.RECIPES for r in rc.rules}
    fall = got["tell me when someone falls"]
    assert fall[1] == "high_recall" and not (fall[0].hold_s or fall[0].absent_s or fall[0].hours)
    floor = got["tell me if someone is lying on the floor for more than 15 seconds"][0]
    assert floor.hold_s == 15
    room = got["tell me if no one is in the room for 2 hours"][0]
    assert room.absent_s == 7200 and room.absent_kind == "person"
    shop = got["tell me if no one is in the room for 30 minutes during work hours"][0]
    assert shop.absent_s == 1800 and shop.hours == [(9 * 60, 17 * 60)]
    stove = got["tell me if the stove is on and nobody is near it for more than 5 minutes"][0]
    assert stove.hold_s == 300 and stove.absent_s == 0
    assert got["tell me if there is smoke or fire"][1] == "high_recall"
    assert got["tell me when someone takes medicine"][1] == "balanced"


def test_catalog_and_lookup():
    assert R.recipe("eldercare").title == "Eldercare" and R.recipe("nope") is None
    cat = R.catalog()
    assert cat[0]["rules"][0]["instruction"].startswith("tell me")
