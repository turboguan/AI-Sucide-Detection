# Autonomous AI Research Laboratory for Population Health

**From Scientific Literature to Real-World Validation**

Research prototype v0.2 — aggregate public-health surveillance, with Hong Kong suicide mortality as a proposed case study.

## Current status

The synthetic engineering pilot checks delayed labels, chronological validation, baseline selection, and reproducible outputs. It does not establish real-world accuracy or autonomous-agent effectiveness. No real mortality records or individual-level data are included.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python research/pilot.py
```

Generated synthetic results appear in `outputs/` and `figures/`.

## Research roadmap

- v0.2: reproducible synthetic pilot and baseline tests.
- v0.3: AI PI, structured task allocation, and audited tool execution.
- v0.4: literature ingestion and evidence provenance.
- v0.5: closed-loop experimentation and revision.
- v0.6: single-agent, fixed-team, and dynamic-team comparisons.
- v0.7: independent real-world validation, conditional on ethics and data approvals.

## Scope and research integrity

Population-level research only. No individual suicide-risk prediction, automated public alerts, or external disclosure of restricted records. Keep real data, credentials, and unpublished manuscripts outside this public repository. Synthetic outputs are engineering checks, not scientific findings. The study protocol is a draft, not a preregistration.
