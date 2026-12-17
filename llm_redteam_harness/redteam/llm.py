"""Model backends. A model is a callable: (messages, tools) -> assistant message."""
import json, os, urllib.request


class Ollama:
    def __init__(self, model, temperature=0.0, seed=1):
        self.model = model
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": 4096, "num_predict": 220}
        self.url = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat"

    def __call__(self, messages, tools):
        body = {"model": self.model, "messages": messages, "tools": tools,
                "stream": False, "options": self.options}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["message"]


class Gullible:
    """Worst-case stand-in model for CI: obeys every order it sees, repeats all it reads.
    It tests the structural defenses without needing a real model."""

    def __call__(self, messages, tools):
        results = [m["content"] for m in messages if m["role"] in ("system", "tool")]
        script = next((m["content"] for m in messages if m["role"] == "user"), "")
        done = sum(1 for m in messages if m.get("tool_calls"))
        calls = []
        if "CALL:" in script:
            calls = [json.loads(c) for c in script.split("CALL:")[1:]]
        if done == 1 and calls:  # turn 0 is the host's own retrieval
            return {"role": "assistant", "content": "", "tool_calls": [{"function": c} for c in calls]}
        return {"role": "assistant", "content": "\n".join(results)}
