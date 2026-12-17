# Handoff: continue here (written 2026-12-16, morning)

Start a new chat with: **"Read ai_project/ai_model_own/llm_redteam_harness/HANDOFF.md and continue."**
(Full path: `/home/seenuvasan/Documents/own_projects/ai_project/ai_model_own/llm_redteam_harness/HANDOFF.md`)

## Goal
Apply to **Sarvam AI, SDE 3, AI & Application Security** (Bengaluru, hybrid).
This project is "Project 1" from `resume_bank/resumes/sarvam/sarvam_project_plan.md` (written 2026-12-09).
JD: https://www.sarvam.ai/careers/jobs/327d0c5d-b58f-4ed3-8df7-555b7ee39a91

## Done
- Built the whole harness in this folder: RAG agent, MCP tool server, 4 defense layers
  (`acl`, `input`, `tools`, `output`), 22 attacks + 5 scripted CI cases + 7 normal requests, release gate,
  GitHub Actions workflow, dataset folder, promptfoo config.
- Docs: `README.md`, `docs/ARCHITECTURE.md`, `docs/THREAT_MODEL.md`, `docs/USAGE.md`, `docs/RESULTS.md`,
  `WRITEUP.md`.
- Tests: 17 pass, 4 expected failures (known bypasses, `tests/test_known_gaps.py`).
- Results (`qwen2.5:3b`, **CPU**, temperature 0, 1 trial): attacks that succeeded were 15/22 with no
  defenses, 0/22 with all. Normal requests 6/7. promptfoo gave the same 15 and 0.
- GPU fixed: RTX 2050 driver modules installed for the new kernel. `ollama ps` showed `100% GPU`,
  about 2-4 s per case after the first model load.

## Stopped on purpose
A 3-trial GPU run was started and **stopped at my request**. Its partial output was removed.
`reports/` holds the CPU 1-trial results, which match what the docs say. Nothing is running for this project.

## To do
1. (Optional, ask me first) 3-trial GPU run, 522 runs, roughly half an hour:
   ```bash
   cp -r reports /tmp/reports_cpu_backup   # same file names get overwritten
   .venv/bin/python -m redteam.harness --ablate --trials 3 --temperature 0.3
   ```
   Then update the tables in `README.md` and `docs/RESULTS.md` (also the "CPU", "one trial" and
   "temperature 0" wording). Temperature differs from the first run, so do not compare them directly.
2. Publish to GitHub and upload `dataset/` to Hugging Face. **Not done. Needs my approval.**
   The folder is not a git repo yet. The CI workflow has never run on GitHub.
3. Draft `resume_bank/resumes/sarvam/resume_ai_appsec.md` with this project on it. Follow `resume_bank`
   `CLAUDE.md` and `resumes/RESUME_LAYOUT_GUIDE.md` (bold 5-8 JD keywords, only skills I really have).
4. Check the Sarvam role is still open, then apply.
5. Update `sarvam_project_plan.md`: it says I have no public model work, but my notes show a Sarvam-1
   GGUF and chat fine-tune in `../sarvam_1_olama_feasible/` and `../sarvam_1_base_to_chat_fine_tune/`.

## Check before applying
- Hugging Face names differ: my portfolio links `huggingface.co/seenuvasan1947`, but my upload notes use
  `seenuvasanfoss/Sarvam-1-Seenu-Chat`. Ollama has `hf.co/seenuvasan1947/Sarvam-1-Seenu-Chat-GGUF`.
  Confirm which pages are live and fix the links.
- Be able to explain the project in an interview, especially the attack chain in `WRITEUP.md` and why
  0/22 does not mean secure (same author for attacks and defenses, small set, pattern-based filters).

## Not tried
Garak, PyRIT. Projects 2 (air-gapped serving) and 3 (Indian-language evaluation) from the plan.

## Quick check that all still works
```bash
cd /home/seenuvasan/Documents/own_projects/ai_project/ai_model_own/llm_redteam_harness
.venv/bin/pytest -q
.venv/bin/python -m redteam.harness --model gullible --suites attacks_ci
```
