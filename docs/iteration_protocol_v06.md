# Autonomous Research Iteration Protocol v0.6 — prospective synthetic pilot

Status: proposed before any v0.6 live runs; exploratory engineering study, not a preregistration or evidence of clinical effectiveness. The two prior live runs informed this design and are excluded from the comparison. Human approval and a frozen commit are required before treating the design as confirmatory.

## Question
Does a bounded minimum exploration policy improve the number and quality of distinct, executable scientific hypotheses explored after an initial unsuccessful experiment, relative to a reviewer-controlled early-stop policy? Better prediction is not a condition for success.

## Design
Two policies on the SAME v0.6 controller, dynamic organisation, spec compiler, compiled-local execution and no literature. This isolates minimum-stop enforcement conditional on shared prompts, history and duplicate checks; the control is not an exact historical v0.5.1 replication.

| Arm | Minimum attempted rounds | Maximum attempted rounds | API call cap |
|---|---:|---:|---:|
| A (reviewer-controlled) | 1 | 3 | 40 |
| B (bounded exploration) | 3 | 3 | 40 |

The PI chooses specialists anew each round. Review recommends revise, explore or stop. The deterministic controller overrides early stop below the minimum. A rejected or duplicate proposal counts as an attempted round, not a successful experiment. Distinct spec signatures normalize feature order and inactive hyperparameters; this is a parameter-level check, not proof of conceptual novelty. Python mode uses exact source hashes only and is outside this experiment. Selection is still minimum development Poisson NLL, ties by candidate ID, baseline eligible. No held-out feedback enters agent prompts; the scorer and synthetic generator remain public and in-process, not independently blinded.

## Pilot and frozen comparison
First run both arms with fixtures and one live pair on seed 20261129; exclude that pair from evaluation. After checking logs, freeze the commit, prompt/controller hash, compiler/baseline, requested and provider-reported model identifiers, service/provider, actual generation settings, seed list, execution mode and any literature snapshot (none here). Use one verified provider/model for both arms. The currently observed requested/reported model mismatch must be resolved or explicitly classified as an unverified-provider exploratory experiment, never described as a verified GPT version.

Planned exploratory comparison: 10 synthetic seeds (20261201 through 20261210 inclusive), 2 independent calls/runs per seed and arm, 40 runs. Alternate arm order by seed and replicate; do not tune prompts or candidates after inspecting these held-out results. Record timestamps and all failed runs. Same default data generation, development and held-out origins and label availability. No retry to replace a poor result. If a transient infrastructure failure occurs, retain original and log a single rerun as supplemental only. Both policies have the same maximum opportunities and call cap, not necessarily equal realized token use; record tokens and wall time, and report efficiency separately. No hard total token or wall-time cap is implemented here; API request and worker timeouts remain in effect. Use synthetic data only.

## Outcomes and analysis
Primary engineering outcome: distinct successfully evaluated non-baseline methods per assigned run (0–3). This is intentionally sensitive to the exploration policy, not evidence of scientific intelligence; report attempted rounds, duplicate/invalid rejections, and completion proportion. Record aborted runs as failures with the number of successful candidate development events up to abort; do not silently discard them. Compare paired seed-level means over the two replicates, report mean paired difference and all seed-level differences. If computing an exploratory interval, use paired bootstrap resampling by seed (10,000 resamples, seed 20261203); do not interpret as definitive inference. Report no claim of statistical power.

Secondary outcomes: development best NLL improvement, held-out NLL delta vs locked baseline and MAE for completed runs, proportion selecting baseline, diversity of method families/features, calls, token usage, time, and reviewer stop overrides. For failed runs held-out metrics are missing; report failure rates and completed-pair analyses explicitly, not imputed performance. Review audit logs for whether feedback led to a genuinely different hypothesis; parameter changes alone are not conceptual novelty. A blinded human rubric and external evaluator are future work. No claim of predictive benefit without evidence.

## Execution
Local Mac commands (after activating the project venv and configuring a valid authorized OpenAI-compatible Chat Completions provider):

```bash
python -m unittest discover -s tests -v
python -m research.nowcasting_lab --backend fixture --mode dynamic --attempts 3 --min-attempts 3 --out "local_runs/fixture-v06-$(date +%Y%m%d-%H%M%S)"
python -m research.nowcasting_lab --backend openai --mode dynamic --attempts 3 --min-attempts 1 --seed 20261129 --out "local_runs/v06-A-pilot-$(date +%Y%m%d-%H%M%S)"
python -m research.nowcasting_lab --backend openai --mode dynamic --attempts 3 --min-attempts 3 --seed 20261129 --out "local_runs/v06-B-pilot-$(date +%Y%m%d-%H%M%S)"
```

Inspect summary.json, research_history.json, audit.jsonl and model_lock.json. Do not run the full 40-run comparison until fixture tests pass, live pilot succeeds, model provenance is acceptable and cost is approved. No real data, keys or private documents in GitHub. The future Single/Fixed/Dynamic x literature factorial and real-world validation are separate studies, not part of this pilot.
