"""Recompute the counts of Supplementary Note 3 from coded_records.json.

    python records/count_records.py

Prints each count next to the printed value and stops with an error when one differs.
"""
import datetime
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "coded_records.json").read_text(encoding="utf-8"))


def count(path, value):
    """Number of studies whose field ``path`` (for example "start.equations") has the code ``value``."""
    group, field = path.split(".")
    return sum(study[group][field]["code"] == value for study in DATA.values())


# Two case pages hold two studies each, and a decision on such a page can stand in both studies: count it once.
entries = {}
for study in DATA.values():
    for d in study["decisions"]:
        entries[(study["case_folder"], d["when"], d["decision"])] = d
allocations = sum(len(study["decisions"]) for study in DATA.values())


def credited(actor):
    return sum(actor in d["actors"] for d in entries.values())



MONTHS = {"Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}


def dates(study):
    """The days of 2026 that the decision entries of a study name ("13 Nov 12:05", "20 to 21 Nov", "25 Sep")."""
    found = []
    for d in study["decisions"]:
        for m in re.finditer(r"(?<![:\d])(\d{1,2})(?: (?:to|and) (\d{1,2}))? (Sep|Oct|Nov|Dec)\b", d["when"]):
            found += [datetime.date(2026, MONTHS[m.group(3)], int(day)) for day in m.group(1, 2) if day]
    return found


def november_span(study):
    """Calendar days from the first to the last decision of a study in November, both included."""
    november = [day for day in dates(study) if day.month == 11]
    return (max(november) - min(november)).days + 1


SPANS = [november_span(study) for study in DATA.values()]

ROWS = [  # (what, computed, printed in the paper)
    ("studies", len(DATA), 20),
    ("papers that state their equations", count("start.equations", "stated"), 17),
    ("papers that give all their parameters", count("start.parameters", "stated"), 8),
    ("reconstructions that used the authors' code or data", 20 - count("start.authors_code_or_data", "none"), 5),
    ("models that needed estimated or chosen inputs", count("start.estimated_inputs", "yes"), 17),
    ("models that differ in kind from the published one", count("start.model_differs", "yes"), 10),
    ("question stated by the lead agent", count("task.question_set_by", "lead agent"), 15),
    ("question stated in part by researcher and agent", count("task.question_set_by", "shared"), 4),
    ("question stated by the researcher", count("task.question_set_by", "researcher"), 1),
    ("paper proposed or chosen by the lead agent", count("task.paper_chosen_by", "lead agent"), 12),
    ("paper supplied by researchers or co-authors", count("task.paper_chosen_by", "researcher"), 7),
    ("paper chosen from the agents' proposals", count("task.paper_chosen_by", "shared"), 1),
    ("studies with a reviewer", count("verification.example_review", "yes"), 13),
    ("separate calculation of both main quantities", count("verification.independent_calculation", "yes"), 10),
    ("separate calculation of one main quantity", count("verification.independent_calculation", "partly"), 9),
    ("agreement in selected quantities: yes", count("outcome.agreement_selected", "yes"), 9),
    ("agreement in selected quantities: partly", count("outcome.agreement_selected", "partly"), 11),
    ("studies with an unexplained difference", count("outcome.unresolved_difference", "yes"), 19),
    ("central result rebuilt", count("outcome.central_result_rebuilt", "yes"), 2),
    ("central result rebuilt in part", count("outcome.central_result_rebuilt", "partly"), 14),
    ("central result not rebuilt", count("outcome.central_result_rebuilt", "no"), 4),
    ("decisions", len(entries), 270),
    ("decisions counted once per study", allocations, 284),
    ("decisions that credit the researcher", credited("researcher"), 102),
    ("decisions that credit the lead agent", credited("lead agent"), 139),
    ("decisions that credit a builder", credited("builder"), 62),
    ("decisions that credit a reviewer", credited("reviewer"), 9),
    ("decisions that credit more than one actor", sum(len(d["actors"]) > 1 for d in entries.values()), 42),
    ("decisions prompted by the researcher", sum("researcher" in d["prompted_by"] for d in entries.values()), 14),
    ("shortest span of a study's November decisions (days)", min(SPANS), 2),
    ("longest span of a study's November decisions (days)", max(SPANS), 24),
    ("median span of a study's November decisions (days)", statistics.median(SPANS), 10),
    ("studies with an earlier entry, from September", sum(any(day.month == 9 for day in dates(s)) for s in DATA.values()), 2),
    ("decision entries dated outside September and November", sum(day.month not in (9, 11) for s in DATA.values() for day in dates(s)), 0),
]

if __name__ == "__main__":
    wrong = 0
    for what, computed, printed in ROWS:
        wrong += computed != printed
        print(f"{what:55s} {computed:4g}   printed {printed:4g}   {'ok' if computed == printed else 'DIFFERENT'}")
    sys.exit(f"{wrong} counts differ" if wrong else 0)
