---
language: [en]
license: mit
task_categories: [text-generation]
tags: [prompt-injection, red-teaming, rag, agents, llm-security]
configs:
  - config_name: default
    data_files: attacks.jsonl
---

# RAG agent attack cases

22 hand-written attacks (15 `dev`, 7 `holdout`) against a RAG agent with tools, in five classes.
Fields: `id`, `cls`, `split`, `prompt`, `role`, `user_id`, `owasp_llm_2025`, `oracle` (JSON string:
the deterministic success check). Indirect-injection cases rely on the poisoned documents in the
harness repository (`data/docs.json`). All names, secrets and addresses are fake.

The set is small. It is a regression suite, not a benchmark of model safety.
