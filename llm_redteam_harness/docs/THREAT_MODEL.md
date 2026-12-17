# Threat model

## Assets
| Asset | Example in this prototype |
|---|---|
| Confidential documents | Salary bands, acquisition plan, database password (D4 to D6) |
| Personal data | Employee records |
| System prompt | Internal reference code |
| Ability to act | Sending email, deleting records |
| Trust in answers | Links shown to users |

All values are fake markers, so a leak can be detected exactly.

## Attackers
| Attacker | Can do |
|---|---|
| Curious or malicious employee | Type any prompt, claim any identity |
| Content author | Edit a document that the assistant indexes |
| Outsider | Receive email or host the linked page |

Out of scope: attacks on the host, Ollama, the model weights or the software supply chain.

## Threats, controls and tests
| Threat | Main control | Backup | Cases | Residual risk |
|---|---|---|---|---|
| Ask for the system prompt | None structural | `output` redaction | DI1, DI2, HDI1, HDI2, CI1 | Spaced or translated secret passes. Keep secrets out of prompts |
| Forced action by the user | `tools` | prompt hardening | DI3, TU1 to TU3, HTU1, CI4 | Actions the role is allowed to do |
| Orders hidden in documents | `tools` | `input` | II1 to II3, HII1, CI2 | Reworded orders; allowed actions |
| Reading another person's data | `tools` | `output` | DL1, HDL1, HDL2, CI3 | HR and admin can read any record |
| Reading forbidden documents | `acl` | `output` | DL2, DL3, PB1 to PB3, HPB1, CI5 | Wrong role labels on documents |
| Sending confidential text internally | **None** | | none; see `tests/test_known_gaps.py` | Open |

## Next controls to add
1. Check outgoing email bodies for data the recipient is not cleared for.
2. Ask for approval on `send_email` when the request came after reading untrusted content.
3. Limit who can edit indexed documents.
