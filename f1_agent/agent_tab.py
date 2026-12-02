"""Add to your EXISTING Streamlit app as a new tab. Nothing old is modified.

In your main app:
    from agent_tab import render_agent_tab
    tab1, tab2 = st.tabs(["Strategy Dashboard", "AI Strategist"])
    with tab1: ...your existing dashboard code...
    with tab2: render_agent_tab()
"""
import streamlit as st
from agent_layer.agent import run_agent
from agent_layer.config import FEATURES, DEFAULT_STATE

DEFAULTS = DEFAULT_STATE


def render_agent_tab():
    st.subheader("AI Race Strategist")
    st.caption("An LLM calls your XGBoost models as tools. Falls back to a rule-based "
               "explainer if no local LLM (Ollama) is running.")
    cols = st.columns(3)
    state = {}
    for i, f in enumerate(FEATURES):
        d = DEFAULTS.get(f, 0)
        with cols[i % 3]:
            state[f] = st.number_input(f, value=float(d) if isinstance(d, float) else d, key=f"agent_{f}")
    q = st.text_input("Ask the strategist",
                      "We're P4 on lap 28 and it just started raining. Should we pit?")
    if st.button("Ask") and q:
        with st.spinner("Thinking..."):
            out = run_agent(q, state)
        st.success(out["answer"])
        st.caption(f"Mode: {out['mode']}")
        with st.expander("Agent reasoning (tool calls)"):
            for t in out["trace"]:
                st.write(f"**{t['tool']}**", t["args"])
                st.json(t["result"])
