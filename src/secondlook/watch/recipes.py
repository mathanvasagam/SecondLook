"""One-click rule packs ("recipes") for common settings.

Each rule is an instruction in the phrasing the benchmarks used ("tell me when someone <sentence>"), so a pack starts from wording
with a measured result where one exists. `evidence` names the docs/MEASURED.md entry; "not measured" says so plainly. Time and
sensitivity words are part of the instruction text and are read by watch/temporal.py and watch/sensitivity.py when it is applied
(the planner never sees them).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

FALLS = "GMDCSA-24 falls M205 (recall 28/30, 1/30 false) and URFD Cam0 M210 (26/30, 9/40 false)"
CHARADES = "Charades open-vocabulary set M206 (pooled over 20 rules: recall 32/40, 2/20 false)"
IDLE = "idle false-alert run M212 (rule set of 4 and 8 rules on empty-room video)"
NONE = "not measured"


@dataclass(frozen=True)
class RecipeRule:
    instruction: str
    why: str
    evidence: str


@dataclass(frozen=True)
class Recipe:
    id: str
    title: str
    blurb: str
    rules: tuple[RecipeRule, ...]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rules"] = [asdict(r) for r in self.rules]
        return d


RECIPES: tuple[Recipe, ...] = (
    Recipe("eldercare", "Eldercare", "Falls, a person on the floor, missed medicine and long inactivity.", (
        RecipeRule("tell me when someone falls", "Falls are tuned for recall (high_recall tier).", FALLS),
        RecipeRule("tell me if someone is lying on the floor for more than 15 seconds",
                   "A person still on the floor after a fall.", CHARADES),
        RecipeRule("tell me when someone takes medicine", "A daily medicine log; count it in History.", CHARADES),
        RecipeRule("tell me if someone gets out of bed between 11 PM and 6 AM", "Night wandering.", NONE),
        RecipeRule("tell me if no one is in the room for 2 hours", "Long inactivity in a room that is usually used.", NONE),
    )),
    Recipe("home_security", "Home security", "People at the door and in the house when nobody should be there.", (
        RecipeRule("tell me when someone opens a door between 11 PM and 6 AM", "Doors opened at night.", CHARADES),
        RecipeRule("tell me when someone walks through a doorway between 11 PM and 6 AM", "Movement between rooms at night.",
                   CHARADES),
        RecipeRule("tell me when someone is running", "Running inside is unusual at home.", CHARADES),
    )),
    Recipe("shop_lab", "Shop / lab", "Safety in a workshop, lab or small shop.", (
        RecipeRule("tell me when someone falls", "Falls on a work floor.", FALLS),
        RecipeRule("tell me when someone smokes", "Smoking where it is not allowed.", IDLE),
        RecipeRule("tell me if there is smoke or fire", "Smoke or open flame (high_recall tier).", NONE),
        RecipeRule("tell me if no one is in the room for 30 minutes during work hours", "An unattended shop during opening hours.",
                   NONE),
    )),
    Recipe("kitchen", "Kitchen", "Cooking and a stove left alone.", (
        RecipeRule("tell me when someone is cooking something", "A cooking log.", CHARADES),
        RecipeRule("tell me if the stove is on and nobody is near it for more than 5 minutes",
                   "A stove left alone; the proposer reads the scene, the hold needs 5 minutes in a row.", NONE),
        RecipeRule("tell me when someone opens a refrigerator", "Meals and snacks.", CHARADES),
    )),
)


def recipe(rid: str) -> Recipe | None:
    return next((r for r in RECIPES if r.id == rid), None)


def catalog() -> list[dict]:
    return [r.to_dict() for r in RECIPES]
