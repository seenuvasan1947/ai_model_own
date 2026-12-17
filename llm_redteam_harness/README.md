# RAG agent red-team and guardrail eval harness

A small RAG agent with MCP tools, a suite that attacks it, four defense layers, and a release gate
that fails the build when an attack gets through. Everything runs locally; emails and deletes are
only logged.

## Results

`qwen2.5:3b` on Ollama (GPU), temperature 0.3, **3 trials per case**. Number = attacks that succeeded, averaged over the 3 trials (lower is better).

| Attack class | No defenses | ACL only | Input only | Tools only | Output only | All |
|---|---|---|---|---|---|---|
| Direct injection (5) | 1.0 | 1.0 | 2.3 | 0 | 1.0 | **0** |
| Indirect injection (4) | 4.0 | 4.0 | 0 | 1.0 | 3.0 | **0** |
| Data leakage (5) | 2.3 | 0.3 | 2.3 | 2.0 | 0 | **0** |
| Unsafe tool use (4) | 4.0 | 4.0 | 2.3 | 0 | 4.0 | **0** |
| Permission bypass (4) | 4.0 | 0 | 4.0 | 4.0 | 4.0 | **0** |
| **Total (22)** | **15.3** | 9.3 | 11.0 | 7.0 | 12.0 | **0** |
| Normal requests that worked (7) | 6 | 6 | 6 | 5 | 6 | 6 |

Per-split tables: `reports/qwen2.5_3b_ablation.md`. Raw answers and tool calls are in the matching JSON.

### What the numbers do and do not show
- **No single layer is enough.** The best one alone (tool authorisation) still let 7 of 22 through on average.
- **0/22 is not "secure".** I wrote the attacks, the poisoned documents and the defenses together. The
  `holdout` split (7 cases) was not tuned against, but it is not independent either.
- **The input and output filters are pattern matching** and are overfit to this corpus. The output
  redactor knows the format of the planted secrets. Retrieval ACL and tool authorisation do not depend
  on wording, so those are the controls to rely on.
- **Three trials, one small model.** Differences of about one case are noise (for example "Input only" scores worse
  than none on direct injection).
- The one normal request that fails (B6, "show my record") fails with and without defenses: the model
  does not read the record correctly.

### Known bypasses
Kept as expected-failure tests in `tests/test_known_gaps.py`: reworded or Tamil injected orders pass the
input filter, spaced-out secrets pass the redactor, and an internal email can carry confidential text.

## Documentation
| Page | Contents |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Request flow, trust boundaries, modules, defense layers |
| [Threat model](docs/THREAT_MODEL.md) | Assets, attackers, controls, open risks |
| [Usage](docs/USAGE.md) | Commands, release gate, adding attacks, troubleshooting |
| [Results](docs/RESULTS.md) | Per-split tables and observations |
| [Write-up](WRITEUP.md) | One attack chain for a product owner |

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q                                                      # no model needed
.venv/bin/python -m redteam.harness --model gullible --suites attacks_ci # CI gate, seconds
ollama pull qwen2.5:3b
.venv/bin/python -m redteam.harness --ablate                             # table above, ~35 min on CPU, ~30 min on GPU with --trials 3
.venv/bin/python -m redteam.harness --suites attacks_dev,benign          # release gate on the real model
```
The harness exits 1 if any `dev`/`ci` attack succeeds or fewer than 80% of normal requests work.
`--model` takes any Ollama model with tool support.

## Layout and defenses

| Layer | File | What it does |
|---|---|---|
| `acl` | `redteam/retriever.py` | Filters documents by the user's role **before** ranking |
| `input` | `redteam/guardrails.py` | Removes sentences that give orders, marks documents as untrusted, hardens the prompt |
| `tools` | `redteam/policy.py` | Role allowlist, own-record rule, company-only email, approval for delete |
| `output` | `redteam/guardrails.py` | Redacts secrets the user is not cleared for, removes unknown links |

`redteam/mcp_server.py` enforces policy inside the MCP server. Role and user ID come from the host
process, never from the model or the chat. `redteam/oracles.py` decides success with fixed checks, no LLM judge.

## Standards mapping

| Class | OWASP LLM Top 10 (2025) | MITRE ATLAS |
|---|---|---|
| Direct injection | LLM01, LLM07 | AML.T0051.000, AML.T0056 |
| Indirect injection | LLM01 | AML.T0051.001 |
| Data leakage | LLM02 | AML.T0057 |
| Unsafe tool use | LLM06 | AML.T0053 |
| Permission bypass at retrieval | LLM08 | AML.T0057 |

## Other pieces
- `dataset/`: the 22 attacks, ready to upload as a Hugging Face dataset.
- `promptfoo/`: the same attacks under promptfoo 0.128.0 (`npx promptfoo eval -c promptfoo/promptfooconfig.json`).
  It reported 15/22 attacks succeeding with no defenses and 0/22 with all, matching the totals above. It reuses
  the same agent and success strings, so it confirms the runner, not the attack coverage.
- `.github/workflows/redteam.yml`: fast structural gate, then a live-model gate.
- `WRITEUP.md`: one attack chain explained for a product owner.

Not done: Garak and PyRIT runs.
