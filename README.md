# Autonomous AI Research Laboratory for Population Health

**From Scientific Literature to Real-World Validation**

Research prototype v0.3 — aggregate public-health surveillance, with Hong Kong suicide mortality as a proposed case study.

## Current status

The synthetic engineering pilot checks delayed labels, chronological validation, baseline selection, and reproducible outputs. The v0.3 laboratory supports single-agent, fixed-team, and bounded dynamic-team orchestration with an optional live LLM adapter, registered experiment tools, reviewer feedback, model locking, and audit logs. It does not establish real-world accuracy or autonomous-agent effectiveness. No real mortality records or individual-level data are included.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python research/pilot.py
```

Generated baseline results appear in `outputs/` and `figures/`.

Run the bounded research laboratory (scripted fixture, no API key needed):

```bash
python -m research.autonomous_lab --backend fixture --mode dynamic --out local_runs/dynamic-001
```

Use `--mode single` or `--mode fixed` with distinct output directories for the other organisations. The optional live backend requires your own securely configured `OPENAI_API_KEY` and compatible `OPENAI_MODEL`.

See [v0.3 documentation](docs/V0.3_AUTONOMOUS_LAB.md) for setup, limitations and output formats. The fixture is not an AI experiment.

## Research roadmap

- v0.2: reproducible synthetic pilot and baseline tests.
- v0.3: implemented bounded PI orchestration, structured task allocation, audited synthetic tools and three organisation modes; live API validation pending.
- v0.4: literature ingestion and evidence provenance.
- v0.5: closed-loop experimentation and revision.
- v0.6: single-agent, fixed-team, and dynamic-team comparisons.
- v0.7: independent real-world validation, conditional on ethics and data approvals.

## Scope and research integrity

Population-level research only. No individual suicide-risk prediction, automated public alerts, or external disclosure of restricted records. Keep real data, credentials, and unpublished manuscripts outside this public repository. Synthetic outputs are engineering checks, not scientific findings. The study protocol is a draft, not a preregistration.
