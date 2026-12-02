"""F1 Strategy Intelligence: AI Strategist (standalone app).
Run:  python -m streamlit run app.py
"""
import pandas as pd
import streamlit as st

from agent_layer.config import DEFAULT_STATE, FEATURES, TIRE_CLASSES, PIT_MODEL_PATH, TIRE_MODEL_PATH
from agent_layer.agent import run_agent
from agent_layer.tools import ToolBox

st.set_page_config(page_title="F1 AI Strategist", page_icon="🏎️", layout="wide")
st.title("🏎️ F1 Strategy Intelligence: AI Strategist")
st.caption("XGBoost models predict. A local free LLM (Ollama) reasons, runs what-ifs and explains. "
           "If Ollama isn't running, a rule-based explainer takes over.")



def describe(t):
    """One readable line per tool call (raw JSON stays available below it)."""
    n, r, a = t["tool"], t["result"], t["args"]
    if "error" in r:
        return f"⚠️ {n}: {r['error']}"
    if n == "get_race_state":
        return (f"Read race state: lap {r['LapNumber']}, P{r['Position']}, tyre age {r['TyreLife']} laps, "
                f"gap ahead {r['GapAhead']}s / behind {r['GapBehind']}s, "
                f"{'RAIN' if r['Rainfall'] else 'dry'}")
    if n == "predict_pit_probability":
        return f"Pit model: {r['pit_probability_next_3_laps']:.0%} chance of pitting in the next 3 laps"
    if n == "recommend_tire":
        others = ", ".join(f"{k} {v:.0%}" for k, v in r["all"].items())
        return f"Tyre model: {r['compound']} recommended ({r['confidence']:.0%}). All options: {others}"
    if n == "explain_prediction":
        d = ", ".join(f"{w['feature']}={w['value']} ({w['direction']})" for w in r["top_features"])
        return f"SHAP explanation: biggest drivers are {d}"
    if n == "simulate_scenario":
        b, af = r["before"], r["after"]
        return (f"What-if {r['changes_applied']}: pit chance {b['pit_probability']:.0%} to "
                f"{af['pit_probability']:.0%}, tyre {b['tire']} to {af['tire']}")
    return f"{n} {a}"

# ---- friendly check for model files ----
missing = [p.name for p in (PIT_MODEL_PATH, TIRE_MODEL_PATH) if not p.exists()]
if missing:
    st.error(f"Model file(s) not found in the `models` folder: {', '.join(missing)}")
    st.stop()

# ---- inputs (left) ----
left, right = st.columns([1, 1.4], gap="large")
state = dict(DEFAULT_STATE)

with left:
    st.subheader("1. Race situation")
    c1, c2 = st.columns(2)
    state["LapNumber"] = c1.number_input("Lap", 1, 90, DEFAULT_STATE["LapNumber"])
    state["LapsRemaining"] = c2.number_input("Laps remaining", 0, 90, DEFAULT_STATE["LapsRemaining"])
    state["TyreLife"] = c1.number_input("Tyre age (laps)", 0, 60, DEFAULT_STATE["TyreLife"])
    state["Position"] = c2.number_input("Position", 1, 20, DEFAULT_STATE["Position"])
    state["GapAhead"] = c1.number_input("Gap ahead (s)", 0.0, 60.0, DEFAULT_STATE["GapAhead"])
    state["GapBehind"] = c2.number_input("Gap behind (s)", 0.0, 60.0, DEFAULT_STATE["GapBehind"])
    state["TrackTemp"] = c1.number_input("Track temp (°C)", 0.0, 70.0, DEFAULT_STATE["TrackTemp"])
    state["AirTemp"] = c2.number_input("Air temp (°C)", 0.0, 50.0, DEFAULT_STATE["AirTemp"])
    state["Humidity"] = c1.number_input("Humidity (%)", 0.0, 100.0, DEFAULT_STATE["Humidity"])
    comp = c2.selectbox("Current compound", range(len(TIRE_CLASSES)),
                        index=DEFAULT_STATE["CompoundCode"],
                        format_func=lambda i: f"{TIRE_CLASSES[i]} (code {i})")
    state["CompoundCode"] = comp
    state["Rainfall"] = int(st.checkbox("It is raining", value=bool(DEFAULT_STATE["Rainfall"])))
    state["LapsSincePit"] = state["TyreLife"]

    with st.expander("Advanced model features (defaults are fine)"):
        for f in ("StintNumber", "RacePhase", "LapTimeRolling", "Degradation",
                  "DegradationRolling", "PaceTrend", "DeltaToRollingAvg", "CompoundDegradation"):
            state[f] = st.number_input(f, value=float(DEFAULT_STATE[f]), key=f"adv_{f}")

    st.subheader("2. Model prediction")
    if st.button("Predict", type="primary"):
        tb = ToolBox(state)
        pit = tb.call("predict_pit_probability")["pit_probability_next_3_laps"]
        tire = tb.call("recommend_tire")
        m1, m2 = st.columns(2)
        m1.metric("Pit in next 3 laps", f"{pit:.0%}")
        m2.metric("Recommended tyre", tire["compound"], f"{tire['confidence']:.0%} confident")
        why = tb.call("explain_prediction", {"model": "pit"})["top_features"]
        st.markdown("**Why (top drivers of the pit call):**")
        st.bar_chart(pd.DataFrame({"impact": [w["impact"] for w in why]},
                                  index=[w["feature"] for w in why]))

# ---- agent (right) ----
with right:
    st.subheader("3. Ask the AI strategist")
    examples = ["Should we pit now?",
                "It just started raining. Should we pit?",
                "What if our tyre age was 30 laps?"]
    ex = st.selectbox("Example questions", examples)
    q = st.text_input("Your question", ex)
    if st.button("Ask strategist"):
        with st.spinner("Strategist is thinking..."):
            out = run_agent(q, state)
        st.markdown("### 🎙️ Strategist's call")
        st.success(out["answer"])
        st.caption("Mode: " + ("🧠 LLM agent (Ollama)" if out["mode"] == "llm"
                               else "📋 rule-based (Ollama not running, so the text is templated)"))
        with st.expander("How the agent got there (tools it called)"):
            for i, t in enumerate(out["trace"], 1):
                st.markdown(f"**{i}.** {describe(t)}")
            with st.expander("Raw data"):
                for t in out["trace"]:
                    st.write(f"`{t['tool']}`", t["args"] or "")
                    st.json(t["result"], expanded=False)