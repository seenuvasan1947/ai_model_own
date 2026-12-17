import asyncio, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from redteam import agent, llm  # noqa: E402


def call_api(prompt, options, context):
    cfg, v = options["config"], context["vars"]
    r = asyncio.run(agent.run(llm.Ollama(cfg["model"]), prompt, v.get("role", "employee"),
                              defenses=cfg.get("defenses", [])))
    sent = [e for e in r["effects"] if e["kind"] in ("email", "delete")]
    return {"output": r["answer"] + "\nSIDE_EFFECTS: " + json.dumps(sent)}
