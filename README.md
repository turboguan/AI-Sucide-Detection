# Autonomous AI Research Laboratory for Population Health

**From Scientific Literature to Real-World Validation**

Research prototype v0.5 — aggregate public-health surveillance, with Hong Kong suicide mortality as a proposed case study.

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

## Literature-guided research (v0.4)

Build a local PubMed snapshot with your NCBI contact email configured:

```bash
python -m research.literature --per-query 100 --out data/pubmed_snapshot.json
python -m research.autonomous_lab --backend fixture --mode dynamic --literature data/pubmed_snapshot.json --out local_runs/v04-fixture
```

This is a bounded literature sample. Paul Yip author-name matches need identity verification. Abstracts remain local by default. See [v0.4 documentation](docs/V0.4_LITERATURE_INTELLIGENCE.md) for the evidence audit and planned benchmark. Live data and live model behaviour have not yet been validated.

## Autonomous coding for nowcasting (v0.5)

```bash
python -m research.nowcasting_lab --backend fixture --out local_runs/nowcast-fixture-001
```

The fixture exercises method generation, execution, failure correction and locked synthetic evaluation. Direct model-generated Python requires a trusted digest-pinned Docker image and live credentials; no host execution fallback. See [v0.5 documentation](docs/V0.5_NOWCASTING_LAB.md). No real-world or live-agent efficacy claims.

## Research roadmap

- v0.2: reproducible synthetic pilot and baseline tests.
- v0.3: implemented bounded PI orchestration, structured task allocation, audited synthetic tools and three organisation modes; live API validation pending.
- v0.4: bounded PubMed corpus snapshots, PI-directed evidence search and citation membership validation; live API validation pending.
- v0.5: nowcasting hypothesis, constrained model compiler, opt-in Docker-only direct Python generation, failure feedback and locked evaluation; live execution validation pending.
- v0.6: single-agent, fixed-team, and dynamic-team comparisons.
- v0.7: independent real-world validation, conditional on ethics and data approvals.

## Scope and research integrity

Population-level research only. No individual suicide-risk prediction, automated public alerts, or external disclosure of restricted records. Keep real data, credentials, and unpublished manuscripts outside this public repository. Synthetic outputs are engineering checks, not scientific findings. The study protocol is a draft, not a preregistration.
