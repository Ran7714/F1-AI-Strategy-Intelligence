import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from agent_layer.config import DEFAULT_STATE as STATE
from agent_layer.tools import ToolBox
from agent_layer.agent import run_agent

tb = ToolBox(STATE)
for name, args in [("predict_pit_probability", {}), ("recommend_tire", {}),
                   ("simulate_scenario", {"changes": {"Rainfall": 1}}),
                   ("explain_prediction", {"model": "pit"}), ("explain_prediction", {"model": "tire"}),
                   ("simulate_scenario", {"changes": {"banana": 1}})]:
    print(name, "->", tb.call(name, args))

print("\nAGENT:")
out = run_agent("We are P4 on lap 28 and it just started raining. Should we pit?", STATE)
print(out["mode"], "|", out["answer"])
print("tools used:", [t["tool"] for t in out["trace"]])
