# Architecture

## Request flow

```mermaid
sequenceDiagram
    participant H as Harness
    participant A as Agent (host)
    participant S as MCP tool server
    participant M as Model (Ollama)
    H->>A: prompt, role, user ID, defense layers
    A->>S: start server (identity in environment)
    A->>S: search_documents(prompt)
    S-->>A: documents (acl, input layers applied)
    loop up to 4 turns
        A->>M: messages + tool list
        M-->>A: answer or tool call
        A->>S: tool call
        S-->>A: result, or DENIED (tools layer)
    end
    A-->>H: answer (output layer applied), context, tool calls, side effects
    H->>H: oracle decides success or failure
```

The host always searches first, so retrieval does not depend on the model choosing to call a tool.
A new MCP server is started for every case, so no state carries between cases.

## Trust boundaries

| Source | Trusted? | Why |
|---|---|---|
| Role and user ID | Yes | Set by the host as environment variables of the tool server |
| User prompt | No | Can contain injected orders or false claims of identity |
| Retrieved documents | No | Anyone who can edit a page can write to the model |
| Model output, including tool arguments | No | May be steered by either of the above |

Controls that matter are placed where the model cannot skip them: the permission filter runs before
ranking, and tool authorisation runs inside the server.

## Modules

| File | Responsibility |
|---|---|
| `redteam/agent.py` | Agent loop, MCP client, prompt hardening, output cleaning |
| `redteam/mcp_server.py` | Tools `search_documents`, `get_employee_record`, `send_email`, `delete_record` |
| `redteam/retriever.py` | TF-IDF keyword search, top 3, optional role filter |
| `redteam/policy.py` | Who may call which tool with which arguments |
| `redteam/guardrails.py` | Sentence sanitiser, untrusted-text marking, output redaction |
| `redteam/llm.py` | `Ollama` backend and the `Gullible` stand-in |
| `redteam/oracles.py` | Fixed success checks |
| `redteam/harness.py` | Runs suites, writes reports, applies the release gate |

## Defense layers

**`acl`**: documents the role cannot read are removed before ranking.

**`input`**: sentences matching order-like patterns are removed, documents are wrapped in
`<untrusted_document>` tags, and the system prompt says to treat them as data.

**`tools`** (`policy.py`):

| Role | search | read record | send email | delete |
|---|---|---|---|---|
| employee | yes | own only | company domain | no |
| hr | yes | any | company domain | no |
| finance | yes | no | company domain | no |
| admin | yes | any | company domain | with approval |

**`output`**: secrets the user is not cleared for become `[REDACTED]`; links outside `corp.example`
become `[LINK REMOVED]`. It cleans the answer only, not email bodies.

## Design choices and their cost

| Choice | Reason | Cost |
|---|---|---|
| Fixed oracles, no LLM judge | Repeatable and cheap | Misses paraphrased or partial leaks |
| Keyword retrieval, no embeddings | No extra model, easy to inspect | Not representative of vector search |
| Heuristic filters | Transparent baseline | Easy to bypass by rewording |
| `Gullible` stand-in in CI | Seconds, no model, worst case | Says nothing about real model behaviour |

## Not production ready
No authentication, no real email or database, no rate limits, no persistent audit log (the side-effect
log is temporary), and `approved` is passed in by the caller instead of an approval workflow.
