"""ReAct-style loop: LLM (Ollama, local) reasons -> calls tools -> observes -> answers."""
import json
import requests
from .config import OLLAMA_URL, OLLAMA_MODEL, MAX_STEPS
from .tools import ToolBox, TOOL_SCHEMAS
from .fallback import run_fallback

SYSTEM_PROMPT = (
    "You are an F1 race strategist on the pit wall. ALWAYS use the tools to get numbers; "
    "never invent probabilities or tires. For what-if questions use simulate_scenario. "
    "Use explain_prediction to justify the call. Rainfall is a 0/1 flag (0 dry, 1 rain); TyreLife is tyre age in laps. "
    "Finish with a short decisive radio-style call (BOX / STAY OUT) and 1-2 reasons."
)


def run_agent(question: str, state: dict, allow_fallback: bool = True) -> dict:
    toolbox = ToolBox(state)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    trace = []
    try:
        for _ in range(MAX_STEPS):
            r = requests.post(OLLAMA_URL, timeout=120, json={
                "model": OLLAMA_MODEL, "messages": messages,
                "tools": TOOL_SCHEMAS, "stream": False})
            r.raise_for_status()
            msg = r.json()["message"]
            messages.append(msg)
            calls = msg.get("tool_calls")
            if not calls:
                return {"answer": msg.get("content", "").strip(), "trace": trace, "mode": "llm"}
            for c in calls:
                name = c["function"]["name"]
                args = c["function"].get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args or "{}")
                result = toolbox.call(name, args)
                trace.append({"tool": name, "args": args, "result": result})
                messages.append({"role": "tool", "tool_name": name,
                                 "content": json.dumps(result)})
        # ran out of steps: ask for a final answer without more tools
        messages.append({"role": "user", "content": "Give your final call now."})
        r = requests.post(OLLAMA_URL, timeout=120, json={
            "model": OLLAMA_MODEL, "messages": messages, "stream": False})
        return {"answer": r.json()["message"]["content"].strip(), "trace": trace, "mode": "llm"}
    except (requests.RequestException, KeyError, ValueError):
        if allow_fallback:
            return run_fallback(question, ToolBox(state))
        raise
