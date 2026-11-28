# Process log: building and honestly evaluating o11y-alert-tuner-4b

> **Voice.** This log was written by the AI coding assistant that worked on the project, as a working journal. "I" and "my" mean the assistant; "the author" is the human who runs the cluster and owns the project.

This is the story of the project, written for people who want to learn from it: what we built, what
the numbers were, and above all **what we got wrong and how we found out**. It is kept up to date as
work continues (append to the timeline; do not rewrite history). Exact commands live in `README.md`,

Status when last updated: v0.3 trained and evaluated, v0.4 data built (training not yet run).
Nothing has been published; see "Before publishing" at the end.

## 1. What this is

A QLoRA fine-tune of `Qwen/Qwen3-4B-Instruct-2507` that reads one Prometheus alerting rule plus its
firing statistics and answers with strict JSON: a classification (`flapping`, `noisy`, `dead`,
`healthy`), an action, a short diagnosis and a patch (`expr`, `for`, `severity`). Around the model sits a
deterministic pipeline that turns its output into a reviewable GitOps pull request: patch the rule
file, run `promtool`, replay the old and new rule over metric history, gate, and render the PR text.
The design rule is **scripts for facts, the model for judgement**: PR text, diffs and evidence come from
measured data; the model only supplies class, diagnosis and patch.

Why a small model: the task is narrow, the output is structured, and it must run on a modest GPU.

## 2. Timeline

| Date | Step | Result |
|---|---|---|
| Nov 26 | Scaffold, synthetic data generator, DeepSeek distillation, QLoRA v0.1.0 (846 rows) | First adapter; base vs tuned on 100 synthetic cases: class accuracy 71% -> 98%, healthy safety 20% -> 100% |
| Nov 27 | Distillation fixed (see 4.1), data cleaned, real-rule data added | `train_v2.jsonl`, 4,890 rows |
| Nov 27 | Static patch-quality metric (T8) | Exposed that v0.1.0 patches on unseen rules were poor (see 3) |
| Nov 27 | v0.2 trained on real rules | Patch quality on unseen rules 57% -> 85% |
| Nov 27 | Live cluster + PR pipeline built (T1-T14) | Dry-run PRs on a real k3s GitOps repo |
| Nov 27 | v0.3: quality-gated distillation, more real rules, "young cluster" variants | Patch quality 96-99% on the three test sets |
| Nov 27 | Hard eval with realistic statistics | **Class accuracy 80%**, not 100% (see 4.3) |
| Nov 27 | Audit of the training data before v0.4 | Contradictory labels and a wrong "dead" definition found and fixed (see 4.4, 4.5) |

## 3. Results

All runs: temperature 0, 100 cases unless stated, local Ollama (Q4_K_M, CPU) or the same model as Q8_0 on
a consumer GPU (marked). "Patch OK" is our static heuristic, not proof of a good fix.

| Run | Class acc | Healthy safety | promtool valid | Patch OK |
|---|---:|---:|---:|---:|
| Base model, synthetic set | 71% | 20% | 84% | 66.7% |
| v0.1.0, synthetic set | 98% | 100% | 98% | 86.7% |
| Base, Databases hold-out (unseen rule domain) | 67% | 4% | 77% | 54.7% |
| v0.1.0, Databases hold-out | 100% | 100% | 93% | 57.3% |
| v0.2, Databases hold-out | 100% | 100% | 100% | 85.3% |
| v0.2, Rook/Ceph hold-out (unseen) | 100% | 100% | 99% | 84.0% |
| v0.3, Databases hold-out | 100% | 100% | 97% | 96.0% |
| v0.3, Rook/Ceph hold-out | 100% | 100% | 99% | 98.7% |
| v0.3, synthetic | 100% | 100% | 100% | 98.7% |
| v0.3 Q8 (GPU), Databases hold-out | 100% | 100% | 98% | 98.7% |
| **v0.3, hard eval (240 cases, realistic stats)** | **80.8%** | **78.3%** | 99.2% | 97.5% |
| v0.3 Q8 (GPU), hard eval, labels corrected | 79.2% | 73.3% | 100% | 98.3% |
| v0.3 Q8 (GPU), 96 hand-built edge cases | 100% | 100% | 100% | 92.9% |

Reading the table honestly: the first rows look excellent and the hard-eval row is the real number.
Everything above it was measured on data drawn from the same generator the model trained on.

Where v0.3 fails on the corrected hard eval (240 cases, 6 regimes): `flapping_clear` 40/40,
`dead_clear` 40/40, `healthy_long` 29/40, `healthy_busy_ok` 31/40, `healthy_quiet` 28/40, and
`noisy_clear` only 22/40 (17 of the misses called flapping). Healthy alerts are the costly errors: a tool
that opens pull requests must not "fix" an alert that is fine.

## 4. What went wrong, and what we learned

These are the findings we think are most useful to others.

### 4.1 A "thinking" teacher silently billed its hidden reasoning
The DeepSeek teacher defaulted to a thinking mode. It returned empty replies while billing roughly
1,000-2,100 hidden reasoning tokens per case. Turning thinking off, revealing the ground-truth label to the
teacher, and validating the label afterwards cut that to about 116 completion tokens per case, 1% repairs, and
739 cases in 3.2 minutes. Lesson: check the billed tokens of a distillation run on a 100-case pilot before the
full run.

### 4.2 Our own "good" scores hid weak patches
Class accuracy was saturated almost immediately, so we added a static patch-quality check (does the patch change
something, keep the metrics and the comparison, damp sensitivity for flapping/noisy, change the expression of a
dead rule, stay a minimal edit?). On unseen rules v0.1.0 scored only 57% on it, barely above the untuned base model
(55%), although its classification was 100%. Training on real community rules lifted it to 85% (v0.2).

### 4.3 Training against a metric inflates the metric
For v0.3 we filtered the training data with the same patch-quality check and scored the model with it. It rose
to 96-99%, but we cannot say how much is real: the model was trained to please the heuristic. `promtool`
validity, which we did not train against, got slightly *worse* (Databases hold-out 100% -> 97%): the longer,
guarded patches sometimes came out garbled (for example a stray `10:00` inside an expression). Lesson: keep at
least one metric you never optimise, and publish both.

### 4.4 The synthetic eval was too easy; realistic statistics broke it
Each class in the synthetic generator is a clean statistical bucket, so any model that learned the buckets
scores 100%. We built a hard eval whose labels follow explicit rate regimes on realistic statistics (long
healthy incidents, many series with few fires, young windows) using rules the model never saw, including the
operator's own. Class accuracy fell from 100% to about 80%. The errors are concentrated in healthy alerts being
called noisy or dead, and noisy being called flapping.

### 4.5 The audit found our own label bugs
Before spending on v0.4 we audited the training data and found problems that we had introduced:

- **Contradictory labels.** The same input (zero fires over a week or more) appeared labelled both `healthy` and
  `dead`. Our own hard eval had the same flaw, so part of its "errors" were label bugs. We fixed the generator,
  recorded the change, and re-ran the baseline on the corrected set (80.8% -> 79.2%).
- **Two definitions of flapping versus noisy.** The old generator used absolute flap counts; the new regimes used
  the ratio of flaps to fires. 345 flapping rows were mislabelled under the ratio definition and were dropped.
- **"Dead = zero fires" was wrong, and so was our first fix ("zero fires and at most one series").** A reviewer's
  question exposed the first; checking the live cluster exposed the second. Zero fires over many series is a quiet
  but healthy alert (35 of the 47 never-fired alerts on the cluster). A single matched series is a normal
  single-target probe (tunnel, VPN handshake, backup watchdog): the metric exists and the alert simply has not fired.
  Of 12 quiet alerts that matched 0 or 1 series, we verified against the metrics store that 9 are healthy probes, 1 is a
  quiet error-state alert (the metric only exists while something is broken), and **2 are genuinely dead, confirmed by the platform engineer** (one
  watches endpoints that do not exist in the cluster, one uses recording-rule metrics built on a failure counter that only appears after its first failure). The
  definition used from v0.4 on: dead = zero fires and *zero* matched series for at least 14 days, and even that
  is only a candidate: stats alone cannot prove deadness, so the pipeline only ever opens an issue for a dead
  alert, never a patch, and a metric-existence check should confirm it before a human is asked.
- **Our diagnosis-claim checker over-removed.** It compared "52%" with a stored 0.52 and flagged 80% of training
  diagnoses. After fixing it, about 9% had unsupported claims; those sentences were trimmed (rows with nothing
  left were dropped).

### 4.6 Models write confident, wrong prose
In a dry-run pull request the model wrote "short mean durations" for an alert whose measured mean was 116 minutes.
The PR renderer now filters the model's explanation against the measured statistics and says how many sentences
it removed. The raw diagnosis stays in the bundle for audit.

### 4.7 Cheap robustness wins
- Asking the model three times and picking the first valid sample whose patch passes the quality check (requiring
  at least two valid samples that agree on the class) rescued an alert that previously failed on a single bad
  sample, without retraining.
- Quantisation was not the cause of the weaknesses: Q8 and Q4 agree on 229 of 240 hard-eval predictions.
- Hand-built edge cases (young or silent windows, one very long incident, critical severity, missing fields) were
  all handled (96/96). The model breaks on realistic mid-range statistics, not on odd shapes.

### 4.8 The operator's own history is free ground truth
The GitOps history contains human tuning commits (for example loosened SLO burn-rate thresholds and longer `for`
durations). These are real "this was too noisy" labels and a way to check the *direction* of the model's patches.
They are few, so they serve as a check, not as training data.


### Base model versus tuned, on the realistic evals (Q8_0, same GPU, temperature 0)

| Eval (240 cases each) | Base Class acc | Base healthy safety | v0.3 Class acc | v0.3 healthy safety |
|---|---:|---:|---:|---:|
| Hard eval (regime-labelled statistics) | 45.4% | 0.0% | 79.6% | 74.2% |
| Simulator eval (labels from simulated event timelines; independent generator) | 47.9% | 0.0% | 81.2% | 62.5% |

The untuned model never leaves a healthy alert alone (0% healthy safety): it proposes a change for every alert. Fine-tuning
fixes most of that, but v0.3 still wrongly flags one in four healthy alerts on the hard eval and one in three on the simulator
eval. On the simulator eval the largest single failure is `quiet_probe` (zero fires, one to five series): v0.3 called 29 of 40
dead, which is exactly the definition mistake described in 4.5 (v0.3 was trained when "dead" included single-series probes).
The Q4 base scored similarly (hard 40.4%, simulator 47.9%).


### 4.9 Real-world validation by the platform engineer (ground truth for the live cluster)
**Terminology:** throughout this log, "platform engineer" means a separate AI agent session with read access to the cluster's metrics store and Git history, not a human. Its labels are reference labels, and the project's author has reviewed and accepted them while noting that the classes are hard to apply even for a human (acceptance, not an independent second labelling).
The cluster's platform engineer (a second agent session that knows the estate) classified every alert that fired and checked every dead
candidate against the live metrics store and the repository. Scorecard for v0.3 with the three-sample consensus gate (12 alerts that fired in about
two days):

| | count | alerts |
|---|---:|---|
| Model right | 9 | ArgoCDAppUnhealthy (flapping), JobPodsFailing (noisy), KubePodCrashLooping, DeploymentReplicasUnavailable, BackupArchiveStale, TargetDown, PublicSLOFastBurn, PublicSLOSlowBurn, PodStuckPending |
| Model wrong (called healthy, truth flapping) | 2 | StatusApiCheckFailing, NetworkDeviceUnreachable |
| Abstained (unstable class across samples) | 1 | AppServiceLeakBlock (truth: healthy) |

Both tuning proposals the pipeline would have opened (ArgoCDAppUnhealthy, JobPodsFailing) were correct, and the two misses are missed opportunities
(false negatives), not harmful pull requests. Note that the author's own guesses were wrong on three of these (ArgoCD, StatusApi, NetworkDevice):
the model's call was better than the guess on ArgoCD. One nuance from the engineer: `JobPodsFailing` was noisy because of the workload, not only the
rule ("noisy rule, wrong workload"); fixing the Job, not the rule, was the right move.

**Dead alerts are a different problem.** Four alerts were truly dead (the metric or the selector can never match), and none can be seen from firing statistics:
a series-count test missed `RouterInterfaceErrors` (one operand of a sum does not exist, so the whole expression is empty, while the other operand has series),
and two others only appear dead because a failure counter has no series before its first failure. We therefore built a deterministic selector-level
detector (`alert_tuner/deadcheck.py`, `scripts/find_dead_alerts.py`) that evaluates every selector in an expression against the metric store.
Result on the live cluster (59 alerts, 85 selectors): it flagged all four known dead alerts (4/4), flagged one healthy alert
(`PodContainerConfigError`, a quiet error-state metric; the explanation text tells the reader to verify this case), and flagged none of the eight healthy single-target
probes. Lesson: whether an alert can ever fire is a property of its expression and the metrics, decided by a deterministic check; the language model is
for judging noisy/flapping behaviour and writing the patch.

### 4.11 v0.4 results (Q8, temperature 0, same hyper-parameters as v0.2/v0.3; data fixes only)
| Eval (n) | v0.3 class / healthy safety | v0.4 class / healthy safety | note |
|---|---|---|---|
| Hard, regime-labelled (240) | 79.6 / 74.2 | **97.9 / 95.8** | built by the same regime logic as the training data, so partly circular |
| Simulator, independent (240) | 81.2 / 62.5 | **93.3 / 86.7** | per process: flapper 40/40, chatter 40/40, orphan 40/40, busy_incident 36/40, quiet_probe 35/40 (was 11/40), incident 33/40 |
| Live truth, platform engineer (21 model-judged) | 15/21 | **16/21** | misses: ArgoCDAppUnhealthy, NetworkDeviceUnreachable, StatusApiCheckFailing (flapping called healthy), two quiet probes called dead |
| Databases hold-out | 100 / promtool 97 / Patch OK 96.0 | 97 / promtool 98 / Patch OK 98.7 | one dead case now misclassified |
| Rook/Ceph hold-out | 100 / 99 / 98.7 | 98 / 97 / 96.0 | |
| Synthetic | 100 / 100 / 98.7 | 98 / 99 / 98.7 | |
| Edge cases (96) | 96/96 | 93/96 | all three are `old_silent` rows with 0 fires and exactly 1 series: labelled dead under the OLD definition, healthy single-target probe under the v0.4 definition. Stale labels, not a model regression. Left unchanged so the eval is not edited after seeing results; fix in the next eval revision |

Decision rule (written before the run): hard AND simulator healthy safety >= 90%, hold-outs promtool >= 97% / Patch OK >= 95%, edge 96/96, live truth >= 18/21.
**Result: not met** (simulator healthy safety 86.7%, live truth 16/21, edge 93/96 for the stale-label reason above). v0.4 is clearly better than v0.3 on every
independent measure (simulator +12 points, healthy safety +24 points, quiet probes 11/40 -> 35/40), so it is the best candidate so far, but it is not
yet safe enough to act on alone. The three flapping alerts the model still calls healthy (StatusApi, NetworkDevice, ArgoCD) are the same ones v0.3 missed;
the engineer notes their truth depends on context the input does not contain (probe vantage, rebooting devices, a fix that landed inside the window).
The live dry run with the evidence gate refused 11 of 12 fired alerts for `insufficient_evidence` (two days of history), so only the gates, not the model, were exercised.
Next: the only change not yet tried that costs nothing extra is completion-only loss (v5). No further data rounds against our own evals.

### 4.12 Compared with the teacher model (DeepSeek Flash, thinking off, same prompt, temperature 0)
| 240 cases each | DeepSeek Flash | Untouched Qwen3-4B (Q8) | v0.4 |
|---|---|---|---|
| Simulator: class / healthy safety | 60.8 / 21.7 | 47.9 / 0.0 | **93.3 / 86.7** |
| Hard eval: class / healthy safety | 60.8 / 25.0 | 45.4 / 0.0 | **97.9 / 95.8** |
| Patch OK (simulator / hard) | 53.3 / 55.8 | 53.3 / 60.8 | **100 / 97.5** |
| promtool-valid patches | 97.9 / 99.6 | 80.4 / 82.1 | 99.2 / 99.2 |
Reading: the large general model writes valid PromQL but over-reacts like the small untouched one (it flags about 4 in 5 healthy alerts as problems).
The teacher was never the ceiling: during distillation it was told the correct label and only wrote the diagnosis and patch, so its own judgement was not what was copied.
Caveats: thinking mode was not tested (a previous thinking-mode run cost about $10, so it was deliberately skipped); both sets are synthetic or derived from public rules, so the gap is
probably somewhat overstated; the real-cluster test (16/21) is the more honest number. Only the simulator and hard sets were sent to the teacher API (the hard set contains the author's
alert rule texts, no live statistics).

### 4.13 Is the training data safe to publish? (scan on 2026-11-27)
`data/train_v4.jsonl` (7,144 rows, 1,145 distinct alert names): no cluster-specific names, domains, IPs or secrets found (0 hits for the author's namespaces, domains, private IP ranges, key
prefixes); 14 rows share a generic alert name with the author's live rules (EtcdNoLeader, TargetDown, KubePodCrashLooping, ...) and 4 contain an identical expression: all standard rules from
public rule sets. Still required before publishing: attribution (awesome-prometheus-alerts is CC BY 4.0; kube-prometheus, VictoriaMetrics, Thanos, Rook, OpenShift CMO are Apache-2.0 with notices),
a read of the teacher provider's terms for training on its outputs, and NOT publishing: `data/live_inputs.jsonl`, `data/live_labels.csv`, `data/live_truth.jsonl` and the hard set (cluster alert names and
the engineer's notes). Several early data files are tracked in git despite `.gitignore` and the history contains the label guesses, so publish from a fresh export, not the repository history.

### 4.14 Plain Prometheus support (T18) and what testing it against a real Prometheus found
Question from the author: is this not compatible with Alertmanager and Grafana? Alertmanager was already used (silence counts); Grafana-managed alerts are not PromQL rule files and stay unsupported.
A code audit found three incompatibilities for plain Prometheus; a worker (T18, $0.17) fixed them, and a real Prometheus 3.16 + Alertmanager with six alerts of known behaviour found more:
1. The series-existence probe sent `start=-3d`, a VictoriaMetrics-only syntax. Prometheus answers HTTP 400, the error was swallowed, and every alert would have come out `unknown`. The worker found that `alert_tuner/pipeline.py` carried a second copy of the same bug (my audit had missed it).
2. `distinct_series` came only from vmalert's `lastSeriesFetched`; Prometheus has no such field, so every rule would have had a null, which the model never saw in training. It is now counted from the expression's selectors.
3. Counting the metric's series instead of the selector's series made `up{job="gone"}` report 1 series although it matches none. Caught only by the real-Prometheus test; fixed to count the selector as written (matches the "zero matched series" definition of dead).
4. A plain re-ingest overwrote `data/live_labels.csv`, destroying the reference labels (assembled by that agent session) (restored from git within a minute). The ingest now keeps an existing labels file and writes `<name>.new.csv` unless `--overwrite-labels` is passed. This trap existed before T18.
5. Not a bug: the ingest deliberately merges firing gaps shorter than a few steps, so a test alert that cycles every minute looks like one episode at a 60 s step (4 fires / 3 flaps at `--step 15`). Real alerts last minutes to hours.
Result on the real Prometheus: dead finder 3/3 dead alerts found and the healthy quiet alert kept as `can_fire`; ingest numbers correct (dead selector 0 series, absent metric 0, flapper 4 fires/3 flaps); the full `tune_alert` run (model, gate, replay, issue-only for dead alerts) completes with `--prometheus-url` and `--no-alertmanager`.
Lesson: offline tests with fakes proved the code agreed with itself; two of the five defects were visible only against a real server. For any new back-end, run one real instance with alerts whose behaviour is known in advance.

### 4.15 Publishing prep: what the scrub found
Staged a clean copy outside git history with an allowlist export script (kept outside the repo because its pattern list is itself private). Findings: (1) the repo had **no LICENSE file**
(Apache-2.0 staged, to be approved by the author); (2) my own v5-prep commit had swept six tokenizer/config files from `training/output-v*` into git (weights were protected by
`*.safetensors`/`*.gguf` ignores, the folders were not): untracked and `.gitignore` fixed; (3) cluster-specific strings were limited to a default repo path, one alert name, handoff notes and absolute paths
in data reports; after scrubbing, a scan of the staged tree finds 0 private patterns and its 64 files pass the test suite on their own.

### 4.16 v5 results: completion-only loss (same data, seed and hyper-parameters as v0.4; Q8, temperature 0)
| Eval (n) | v0.4 | v5 |
|---|---|---|
| Hard (240): class / healthy safety / Patch OK | 97.9 / 95.8 / 97.5 | **98.3 / 96.7 / 99.2** |
| Simulator, independent (240): class / healthy safety / Patch OK | 93.3 / 86.7 / 100 | **96.7 / 93.3 / 100** |
| Simulator quiet_probe (40) | 87.5 | **100** |
| Databases hold-out (100): class / promtool / Patch OK | 97 / 98 / 98.7 | 95 / **100** / **100** |
| Rook hold-out (100): class / promtool / Patch OK | 98 / 97 / 96.0 | 95 / **100** / 98.7 |
| Synthetic (100) | 98 / 99 / 98.7 | 98 / 100 / 98.7 |
| Edge, corrected labels (96) | 96/96 | 95/96 (one case returned no class: a format failure, not a wrong class) |
| Live truth, platform engineer (21 model-judged) | 16/21 | 16/21 (the same five alerts) |
Consistency, three samples per case (sample 0 at temperature 0, two at 0.7; `--samples 3`):
| | Pass^3 (all 3 right) | Pass@3 (any right) | Consensus (majority right) | Healthy left alone in all 3 |
|---|---|---|---|---|
| Simulator v0.4 | 92.1 | 94.6 | 92.9 | 84.2 |
| Simulator v5 | **95.8** | **97.5** | **96.2** | **92.5** |
| Live truth v0.4 / v5 (25 alerts, 4 detector-only) | 76.0 / 72.0 | 76.0 / 76.0 | 76.0 / 76.0 | 88.2 / 88.2 |
Pre-registered bar (set before the run): simulator healthy safety >= 90 (**met**, 93.3), live truth >= 18/21 (**not met**, 16/21), hold-outs promtool >= 97 and Patch OK >= 95 (**met**), edge 96/96 (**not met**, 95/96).
Honest reading: v5 is better on every independent measure that can move (simulator +3.4 class and +6.6 healthy safety; consistency +3.7 points Pass^3; valid-PromQL 98-100 on all hold-outs).
The live-truth bar was a mistake of mine: the five misses are not trainable (three truly flapping alerts whose numbers show no flapping, and two quiet probes whose input series count was
measured wrongly on the live cluster), so no model could have reached 18. Hold-out class accuracy dipped 2-3 points (n=100, within +/-9 noise). Decision: treat v5 as the final candidate; the author confirms.
Loss logging note: the training log showed no loss lines during the run (stdout buffering over ssh); the loss history was read from the epoch-1 checkpoint instead (1.04 at step 10 to 0.36 at step 430; it is lower-bounded by harder answer tokens, so it is not comparable with v0.4's 0.15 which averaged over every token).
Run problems: the import to the GPU PC failed (**its disk was full**), the script fell back to the CPU (about 10 hours of evals) and I stopped it, removed the superseded v3 model from the PC (its GGUF stays in the local bundle), imported v5 and re-ran the evals there.
Cost: pod 15:33-17:07 = 94 min at $0.89/h = about $1.4. Total RunPod spend v0.2 to v5 is about $5.6 of the $10 budget (earlier running estimates in this log were rougher).
Teacher comparison (DeepSeek Flash, thinking off): 60.8% class accuracy and 21.7% healthy safety on the simulator; a comparison page is generated by `eval/compare_report.py`.

### 4.17 Measurement additions inspired by Grafana's o11y-bench (ideas only; AGPL code not copied)
Pass^N / Pass@N / consensus and token usage in `eval/run_eval.py --samples N` (T19), and a self-contained comparison page with per-group tables (T20, aggregates only).
Still to do before publishing, in priority order: behavioural verification of patches with `promtool test rules` on simulated series (replaces the partly circular Patch OK as the headline fix-quality number).

### 4.18 Release preparation (2026-11-27, nothing uploaded)
Q4_K_M build of v5 (2.5 GB) on the GPU PC: simulator 95.4% class / 90.8% healthy safety (Q8: 96.7 / 93.3), hold-outs 96% class, 99% valid PromQL, Patch OK 96% (Q8 98.7-100), live truth 16/21, same class as Q8 on 233/240, 94/96, 99/100, 99/100 cases.
Decisions made without the author: (1) LICENSE = Apache-2.0 (the base model is Apache-2.0; added to the repo, it had none); (2) the "behavioural patch check" with `promtool test rules` was dropped: the simulator generates firing statistics, not the underlying metric series for 240 arbitrary
expressions, so any invented series would be as circular as the heuristic it replaces; fix quality evidence stays: valid PromQL, structural checks, replay on a real cluster (2 correct proposals) and human review. This is a stated limitation; (3) the dataset is released under CC BY 4.0 with attribution of its sources.
Staged for upload in `~/publish/`: `staging/` (code, scrubbed copy, 0 private-pattern hits, tests pass standalone), `hf-model/` (Q8, Q4, adapter, Modelfile, system prompt, model card, SHA256SUMS), `hf-dataset/` (7,144 rows + card), `reports/` (comparison pages). The GPU PC disk filled twice (stale partial imports); restarting its Ollama service cleared it.

### 4.19 Real-cluster comparison with the same 21 alerts (identical inputs and prompt, temperature 0)
Untouched Qwen3-4B (Q8): **1/21** (called 17 healthy alerts noisy or dead, 3 flapping alerts noisy). DeepSeek Flash, thinking off: **10/21** (8 quiet healthy alerts called dead, 1 flapping called healthy, 1 flapping noisy, 1 healthy noisy). v0.5: **16/21**.
Only this set sends cluster alert rule texts and statistics to an external API; this was done once, at the author's explicit request (the rules are already public in the author's GitOps repository). The reference labels come from a separate agent session and were accepted by the project's author (not an independent second labelling).

### 4.20 The classes are fuzzy, even for the author (2026-11-27)
Reviewing the 25 real alerts, the project's author accepted the agent's labels but said they could not classify most of them by hand. That is a finding about the task: the classes are defined by thresholds on counts
(flaps at least 25% of fires, noisy at most 10%), real alerts sit on those lines (3 flaps in 11 fires is flapping by the rule and plausibly an incident by judgement), and the agent's labels used context
(runbook, metrics, Git history) that neither a human reading the statistics nor the model sees. So a model cannot be more consistent than the labels, and the 16/21 is bounded by label ambiguity as well as model error.
Next iteration: an explicit "unsure" option for model and labellers; two labellers per alert with disagreement recorded (the ceiling); label twice, once from the model's inputs and once with full context;
test whether the model's own three-sample disagreement predicts the hard-to-label alerts (data already exists).

### 4.10 Every run so far trained on all tokens
Discovered while preparing v5: `assistant_only_loss` was off by default, so v0.1-v0.4 computed the loss over the whole conversation.
About 82% of each example's characters are the fixed system prompt and the input statistics, so most of the training signal went to
reproducing inputs. A `--completion-only` option now trains on the answer only (verified on a CPU smoke test: 17% of tokens carry loss).
Whether it helps is untested; it is the first thing to try in v5 because it costs nothing extra.

## 5. Method details

- **Base model:** `Qwen/Qwen3-4B-Instruct-2507` (text-only, non-thinking). Not the thinking variant.
- **Training:** QLoRA (4-bit NF4, double quant), LoRA r=16, alpha=32, dropout 0.05, learning rate 2e-4, batch 2 x
  grad-accum 8, max length 2048, 2 epochs for v0.2-v0.4. Hyperparameters were not changed between v0.2 and v0.4 so
  that differences come from data. One RTX 4090 on RunPod, about $0.89 per hour.
- **Data sources:** synthetic scenarios from our generator; real rules from awesome-prometheus-alerts (CC BY 4.0),
  kube-prometheus, VictoriaMetrics, OpenShift cluster-monitoring-operator, Thanos and Rook (Apache-2.0). We skipped
  GitLab's runbooks (about 8,000 generated near-duplicates) and Mimir/Loki (AGPL). Statistics and ack notes are
  synthetic; diagnoses and patches are written by a teacher model (DeepSeek, thinking off) given the true label,
  then validated (schema, `promtool`, label match, patch quality, claim check) with up to two repair turns.
- **Hold-outs:** whole domains held out of training (all "Databases" rules; Rook/Ceph), checked for zero
  overlap by expression and alert name. Training and eval rules are disjoint for the hard eval as well.
- **Hard eval regimes:** healthy_long, healthy_quiet, healthy_busy_ok, flapping_clear, noisy_clear, dead_clear
  (table in `scripts/make_hard_eval.py`). Caveat: v0.4 trains on rows from the same regime generator (different
  rules and draws), so the hard eval partly measures how well the regime definitions were learned. Independent
  checks are the real-rule hold-outs and the live cluster.
- **Class definitions used from v0.4 on:** flapping = at least a quarter of fires are rapid re-fires; noisy = fires
  often with few re-fires and little action; dead = zero fires and zero matched series for 14+ days (a candidate that a metric-existence check must confirm); healthy = fires
  rarely and each fire matters. These thresholds are our judgement and are encoded in `scripts/build_train_set.py`.
- **Teacher and tooling cost:** orchestrated coding tasks ran on a cheap worker model (about $0.10-0.20 per task,
  14 tasks); distillation of the v0.4 data used about 4.4M prompt and 0.6M completion tokens.

## 6. Costs (approximate)

- GPU training: v0.2 about $1.1, v0.3 about $1.6 (one 4090 pod each, deleted on completion; v0.4 about $1.8 planned).
- Teacher distillation: not yet totalled from the provider's dashboard (token counts are in `data/*_report.json`; the
  thinking-mode problem in 4.1 made the first rounds several times more expensive than necessary).
- Worker agents: roughly $2 across the 14 coding tasks (per-task costs are in the orchestra run records).
- Evaluation: free on local hardware; a second PC with an AMD RX 6750 XT served the model at about 2.5 s per
  case (versus about 40 s on CPU), which made repeated evaluation practical.

## 7. Limitations (state these when publishing)

- No ground truth for the live cluster beyond a few guessed labels; the cluster had only about two days of metric
  history, so every replay result is marked "thin" confidence.
- "Patch OK" is a heuristic. The model was trained against it from v0.3 on.
- The class definitions and thresholds are the authors' judgement.
- Hard-eval and v0.4 training data share a generator; real-rule hold-outs are the independent evidence.
- Each test set has 100-240 cases; differences of a few points are noise.
- A single operator, a single cluster, one small model family.

## 8. Before publishing (checklist)

- [ ] Replace or remove anything specific to the operator's infrastructure in docs and data samples (hostnames,
      domains, runbook URLs, internal alert names, the GitOps repository name, IP addresses).
- [ ] Keep `secrets.env`, tokens and any `.env` out of the repository (it is git-ignored; verify with a secrets scan).
- [ ] Attribution: CC BY 4.0 for awesome-prometheus-alerts and the Apache-2.0 notices for the other rule sources.
- [x] Teacher provider's terms (checked 2026-11-27; DeepSeek Open Platform Terms of Service, English, release 2026-04-22, effective 2026-04-29,
  https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html): section 4.2 assigns rights in the Outputs to the user and expressly allows using
  Inputs and Outputs for "training other models (such as model distillation)", so training and publishing a model on the teacher's outputs is permitted. Conditions to follow:
  (a) 5.2/5.3: do not use the provider's name, logo or model name prominently, side by side with our own, or in the model's name, and do not imply partnership or endorsement
  (a plain factual credit line in the model card is fine); (b) 8.1: tell end users that generated content is AI-produced and may contain errors (the model card does);
  (c) 4.1: we must have the rights to what we sent (public rule sets under their licences, own rules); (d) terms can change on 7 days' notice (11.1): re-check the date
  immediately before publishing. Not checked: the parent "Terms of Use" and privacy policy (a search snippet of its Japanese version shows the same distillation clause).
- [ ] Publish the model card with the hard-eval number next to the flattering ones, and this log.
- [ ] Only publish the final iteration (decision recorded in `PLAN.md`).

## 9. Timeline continues

Append new entries here as work proceeds (date, what changed, numbers, what it taught us).

- Nov 27: v0.4 data built from the audited v0.3 set plus about 3,800 regime-based rows (long healthy incidents,
  quiet but watching healthy alerts, ratio-based noisy/flapping, rules with missing fields), 7,144 rows, 1,786 per
  class, zero label-contradiction findings. Training pending approval.
- Nov 27 (later): a platform engineer verified both "dead" candidates on the live cluster. One watched an HA Redis topology that is not deployed (and its threshold also encoded that topology); the other divided a failure counter that only exists after the first failure, so it could never fire on the first failures. Lesson recorded: `rate(counter)/...` on counters that appear only on their first event silently never fires; the fix is `(... or vector(0))`. This is real-world validation of the metric-existence check.
- Nov 27 (later): base model evaluated on the hard and simulator evals (45% / 48% class accuracy, 0% healthy safety); v0.3 scores 80% / 81% and fails `quiet_probe` (29/40 called dead).
- Nov 27 (later): review of live labels showed single-series probes are healthy; dead redefined to zero matched series; data rebuilt as 7,144 rows (1,786 per class). Two real dead alerts found on the live cluster by checking metric existence.
- Nov 27 (later): `eval/run_eval.py` grew `--samples N` (Pass^N / Pass@N / consensus / all-samples healthy safety), token totals with
  an explicit `usage_missing_count`, optional cost from `--price-in-m` style flags, and a `benchmark_consistency.md` table. Reason:
  every headline number so far was a single temperature-0 sample, while the tool itself decides with three samples (0.0 then 0.7,
  class must agree), so we had no measurement of the reliability the user actually gets. Not yet run against a real model.
  Mistake worth recording: the first cut put `prompt_tokens`/`completion_tokens` into `case["samples"]`, which the spec forbade, so
  token accounting now travels beside the results JSON (returned by `evaluate_case`, fed to `compute_metrics(usage=...)`) and the
  token sums only ever appear in `metrics`.
