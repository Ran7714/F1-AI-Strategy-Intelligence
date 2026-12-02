"""Rule-based 'agent': same tools, template text. Works with NO LLM (e.g. on Render free)."""
import re
from .tools import ToolBox
from .config import RAIN_FEATURE, TIRE_AGE_FEATURE


def _parse_changes(q: str) -> dict:
    q = q.lower()
    changes = {}
    m = re.search(r"rain\D{0,40}?(\d{1,3})\s*%", q) or re.search(r"(\d{1,3})\s*%\s*(?:chance of )?rain", q)
    if m:
        changes[RAIN_FEATURE] = 1 if int(m.group(1)) >= 50 else 0  # model uses a 0/1 rain flag
    elif re.search(r"\b(rain|raining|wet|shower)", q):
        changes[RAIN_FEATURE] = 1
    m = re.search(r"tyre age\D{0,5}(\d{1,2})|tire age\D{0,5}(\d{1,2})", q) or re.search(r"(\d{1,2})\s*laps? old", q)
    if m:
        age = int(next(g for g in m.groups() if g))
        changes[TIRE_AGE_FEATURE] = age
        changes["LapsSincePit"] = age
    return changes


def run_fallback(question: str, toolbox: ToolBox) -> dict:
    trace = []

    def use(name, **args):
        res = toolbox.call(name, args)
        trace.append({"tool": name, "args": args, "result": res})
        return res

    s = use("get_race_state")
    pit = use("predict_pit_probability")["pit_probability_next_3_laps"]
    tire = use("recommend_tire")
    why = use("explain_prediction", model="pit")["top_features"]

    lines = [f"Lap {s.get('LapNumber')}: pit probability next 3 laps is {pit:.0%}. "
             f"Recommended tire: {tire['compound']} ({tire['confidence']:.0%} confidence)."]
    if why:
        drivers = ", ".join(f"{w['feature']}={w['value']} ({w['direction']} pit chance)" for w in why)
        lines.append(f"Main drivers: {drivers}.")

    changes = _parse_changes(question)
    if changes:
        sim = use("simulate_scenario", changes=changes)
        if "error" not in sim:
            b, a = sim["before"], sim["after"]
            lines.append(f"What-if {changes}: pit probability {b['pit_probability']:.0%} -> "
                         f"{a['pit_probability']:.0%}, tire {b['tire']} -> {a['tire']}.")
    call = "BOX this lap." if pit >= 0.6 else "STAY OUT, keep monitoring." if pit < 0.35 else "PREPARE to box next lap."
    lines.append(f"Call: {call}")
    return {"answer": " ".join(lines), "trace": trace, "mode": "rule-based"}
