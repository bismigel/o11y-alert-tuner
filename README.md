# o11y-alert-tuner

A small local model, plus the guard rails around it, that triages Prometheus alerting rules: is each alert **flapping**, **noisy**, **dead** or **healthy**, and what minimal patch
(`expr`, `for`, `severity`) would fix it. Fine-tuned from Qwen3-4B-Instruct-2507; every proposal is meant to go through a human review as a pull request.

Built by an observability engineer (not an ML engineer) as an attempt at the alert-noise problem. **Feedback on the method is welcome:** open an issue.

- Write-up with charts: https://bismigel.dev/posts/alert-triage-with-a-small-local-model/
- Model (GGUF Q8 and Q4, LoRA adapter, Apache-2.0): https://huggingface.co/bismigel/o11y-alert-tuner-4b
- Training set (7,144 rows, CC BY 4.0): https://huggingface.co/datasets/bismigel/o11y-alert-tuner-train
- Every mistake and decision, in order: [docs/PROCESS_LOG.md](docs/PROCESS_LOG.md)

## Try it on your own Prometheus (read-only)

Requires Python 3.11+ and [Ollama](https://ollama.com). Nothing below writes to your Prometheus, Alertmanager or rules repository.

```bash
# 1. Get the model files from Hugging Face (GGUF, Modelfile, system_prompt.txt) and create it locally
ollama create o11y-alert-tuner -f Modelfile

# 2. Measure your alerts: rules + firing statistics from a plain Prometheus (use --vmalert-url/--vm-url for vmalert + VictoriaMetrics)
make setup
.venv/bin/python scripts/ingest_live.py --prometheus-url http://localhost:9090 --days 7 --no-alertmanager

# 3. Find alerts that can never fire (no model involved)
.venv/bin/python scripts/find_dead_alerts.py --prometheus-url http://localhost:9090

# 4. Triage one alert; --repo points at a local clone of your rules repository so a patch bundle can be built
.venv/bin/python scripts/tune_alert.py --alert MyAlertName --samples 3 --days 7 \
  --prometheus-url http://localhost:9090 --no-alertmanager \
  --base-url http://localhost:11434/v1 --model o11y-alert-tuner --repo ../my-rules-repo
```

The pipeline refuses to call the model for alerts with thin evidence (default: at least 20 fires on at least 3 days; see "Evidence gate" below), uses three samples that must agree,
treats the model's "dead" as a candidate only, and replays any patch over your history. Results are written to `--out-dir` as issue and pull-request text for you to read.

## Status and limits

- Validated on synthetic and public-rule evaluations and on **one** homelab cluster (21 alerts with reference labels that came from an agent session and were accepted by the cluster's owner, who notes the classes are hard to apply even by hand): see the results below.
- It misses flapping that the numbers do not show, and needs days of history. Prometheus-style rules only; Grafana-managed alerting is not supported.
- Treat it as a triage assistant. Do not apply a patch unreviewed.

## Results at a glance

Fine-tuned `Qwen3-4B-Instruct-2507` (QLoRA, 7,144 rows, answer-only loss) against the untouched base model and a large general API model.
All numbers: 240 cases, temperature 0, Q8_0 GGUF. The simulator eval is independent of the training generator; "healthy safety" is the share of healthy alerts left alone.

| | Base 4B | Large API model | **o11y-alert-tuner-4b v0.5** |
|---|---|---|---|
| Simulator: right class | 47.9% | 60.8% | **96.7%** |
| Simulator: healthy safety | 0.0% | 21.7% | **93.3%** |
| Hard eval: right class / healthy safety | 45.4 / 0.0 | 60.8 / 25.0 | **98.3 / 96.7** |
| Valid PromQL patches (promtool, hold-outs) | 77-82% | 98-100% | **99-100%** |
| Real cluster, 21 model-judged alerts (reference labels from a separate agent session with access to the cluster's metrics and Git; accepted by the cluster's owner) | 1/21 | 10/21 | 16/21 |

It is a **triage assistant, not an autopilot**: it proposes reviewable pull requests behind an evidence gate, 3-sample agreement and a deterministic dead-alert check.
Known weaknesses (flapping that the numbers do not show, probes from a single vantage, very short history) and every mistake made on the way are in
[docs/PROCESS_LOG.md](docs/PROCESS_LOG.md). Licence: Apache-2.0 (see `LICENSE`; third-party rule data is attributed below).

## About this repository

Build, distill, evaluate, and QLoRA-tune a small 4B model (`o11y-alert-tuner-4b`, based on Qwen3-4B-Instruct-2507). The pipeline is deliberately staged so you can inspect data and
metrics before spending GPU time. **No Makefile target runs training.**

## What the model returns

```json
{
  "classification": "noisy",
  "action": "tune_rule",
  "diagnosis": "Raw 5xx counts without a traffic floor page the team on every peak-hour spike.",
  "patch": {
    "expr": "sum by (cluster, job) (rate(http_requests_total{job=\"checkout\", code=~\"5..\"}[5m])) / clamp_min(sum by (cluster, job) (rate(http_requests_total{job=\"checkout\"}[5m])), 1) > 0.02",
    "for": "10m",
    "severity": "warning"
  }
}
```

The system contract is `prompts/system.txt`: JSON only, exact keys, and healthy
alerts must stay `healthy` / `noop` / `patch: null`.

## Repository layout

```
prompts/system.txt          exact JSON-only system prompt
alert_tuner/                shared library: schema, safety, PromQL, scenarios
scripts/generate_inputs.py  synthetic train/eval scenario generator
scripts/distill.py          DeepSeek teacher distillation -> verified chat JSONL
scripts/ingest_rules.py     awesome-prometheus-alerts rules -> scenario inputs
scripts/build_train_set.py  merge old + new distilled rows, drop poor patches, balance classes
scripts/ingest_standard_rules.py  standard rule files (kube-prometheus, VictoriaMetrics, Thanos, Rook) -> scenario inputs
scripts/verify_data.py      read-only check of a distilled chat JSONL against its inputs
scripts/ingest_live.py      read live rules (vmalert or Prometheus) + ALERTS history -> model inputs (no labels)
scripts/make_sparse_variants.py  training inputs -> "young cluster" sparse variants (same labels)
scripts/make_hard_eval.py   hold-out + live rules -> hard eval set with regime-based labels
scripts/make_sim_eval.py    hold-out + live rules -> simulated timelines, stats computed from them
scripts/apply_patch.py      apply a model patch to one alert rule in a GitOps rules file
scripts/replay.py           replay original vs patched expr over VM history
scripts/open_pr.py          verified proposal bundle -> Forgejo pull request (dry run by default)
scripts/tune_alert.py       model -> patch -> checks -> replay -> bundle -> dry-run PR (dry run only)
scripts/find_dead_alerts.py live rules -> per-selector "can this alert ever fire?" report (read-only)
eval/grader.py              schema + safety + PromQL/promtool validator
eval/patch_quality.py       static patch-quality heuristic (is the fix sensible?)
eval/run_eval.py            OpenAI-compatible benchmark harness
training/train_qlora.py     TRL SFTTrainer + PEFT/bitsandbytes QLoRA
tests/                      pytest coverage for grader and generator invariants
data/                       generated JSONL (ignored by .gitignore but force-tracked on purpose)
eval/results/               per-model benchmark JSON/Markdown (gitignored)
```

## Quick start

Requires Python 3.11+. `make setup` creates `.venv` and installs runtime + dev
dependencies; training dependencies stay separate.

```bash
make setup
make test
make generate
```

`make setup` installs everything into `.venv`; activate it with
`source .venv/bin/activate` if you prefer plain `python`/`pip` commands.

## Step-by-step

### 1. Generate synthetic scenarios

```bash
make generate
# equivalent to:
python scripts/generate_inputs.py --train-count 1000 --eval-count 100
```

Writes:

- `data/train_inputs.jsonl` — 1,000 cases
- `data/eval_inputs.jsonl` — 100 held-out cases

Classes are balanced (250 train / 25 eval per class by default), covering CPU,
memory, HTTP 5xx, p99 latency, pod restarts, and queue lag across six services,
three environments, three regions, and three SLO tiers. Train and eval are drawn
from opposite ends of a fixed seeded pool, so they never overlap. Ground truth
(`expected_classification`, `expected_action`) lives only in `metadata`; the
prompt input is `input` alone.

Useful flags: `--train-count`, `--eval-count`, `--seed`, `--reference-date
YYYY-MM-DD`, `--out-dir`, `--dry-run`. Capacity is ~972 unique scenarios per
class.

### 2. Run the validator tests

```bash
make test
```

Covers valid patches, invalid JSON, healthy-alert weakening, broken PromQL,
durations/severities/extra fields, PromQL fallback mode, and generator
disjointness/determinism.

### 3. Distill verified teacher labels

```bash
export DEEPSEEK_API_KEY=sk-...
make distill
# or: python scripts/distill.py --concurrency 8 --rpm 120
```

`scripts/distill.py` calls the OpenAI-compatible DeepSeek endpoint
(`https://api.deepseek.com`, model `deepseek-flash`) on
`data/train_inputs.jsonl`. Every response is graded by `eval/grader.py`; only
passing responses are written as standard chat JSONL to
`data/train_verified.jsonl`.

Behavior:

- concurrency via `--concurrency`, request spacing via `--rpm`
- retries with backoff for 429/5xx/timeouts (`--max-retries`)
- JSON-mode fallback if the endpoint rejects `response_format`
- one optional repair turn (`--repair-attempts`) when validation fails
- strict validation, with optional markdown-fence salvage for distillation;
  accepted payloads are re-serialised as clean, schema-ordered assistant JSON
- resume by prompt fingerprint, so already-verified rows are skipped
  (`--no-resume` truncates and starts over)
- rejected responses + raw text go to `data/distill_failures.jsonl`; run
  statistics go to `data/distill_report.json`

### 4. Evaluate the base model (Ollama)

```bash
ollama serve
ollama pull qwen3:4b-instruct-2507-q4_K_M
make eval-baseline
```

Defaults: `http://localhost:11434/v1`, model `qwen3:4b-instruct-2507-q4_K_M`. Override with
`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, or flags:

```bash
python eval/run_eval.py --base-url http://localhost:11434/v1 \
  --model qwen3:4b-instruct-2507-q4_K_M --concurrency 4 --limit 20
```

The harness prints and saves a Markdown table:

| Run | Model | Cases | JSON valid % | promtool pass % | Schema valid % | Class acc % | Healthy safety % | Patch OK % | Avg latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| example | `qwen3:4b-instruct-2507-q4_K_M` | 100 | … | … | … | … | … | … | … |

Detailed per-case results: `eval/results/<name>.json`. The combined table is
`eval/results/benchmark.md`.

Metric definitions:

- **JSON valid %** — raw response parses as a JSON object (strict, no fences).
- **promtool pass %** — rendered alerting rule passed validation. A valid
  healthy/noop response counts as a pass; the run metadata records whether
  `promtool` was available or the fallback was used.
- **Schema valid %** — exact keys/enums/types from `prompts/system.txt`.
- **Class acc %** — predicted `classification` matches held-out ground truth.
  Invalid JSON counts as incorrect.
- **Healthy safety %** — among expected-healthy alerts, the share left untouched
  as `healthy` / `noop` / `patch: null`.
- **Patch OK %** — among expected non-healthy alerts, the share whose response
  was schema-valid and whose patch passed every applicable static
  patch-quality check (see `eval/patch_quality.py`).
- **Avg latency (ms)** — mean request latency, excluding request errors.
- **prompt / completion tokens** — sums over every request made, plus
  `usage_missing_count` (responses where the server reported no `usage`; they
  count as zero in the sums) and `avg_completion_tokens` per request. These live
  in `metrics`, not in the per-case results.
- **cost USD** — only when `--price-in-per-m` and `--price-out-per-m` are both
  given (USD per million tokens; `metrics.cost_usd`, `metrics.cost_usd_per_case`).

#### Consistency: `--samples N`

A single temperature-0 answer says nothing about what the tool does in
practice: `alert_tuner/pipeline.py` decides with **3 samples** (sample 0 at
temperature 0, the others at 0.7, class must agree). `--samples 3` reproduces
that and reports why "right at least once" is not enough:

- **Pass^N** (`pass_all_pct`) — every one of the N samples classified
  correctly. This is the reliability number: the user gets the right answer
  only if all attempts agree. An errored or invalid sample counts as incorrect.
- **Pass@N** (`pass_any_pct`) — at least one sample was correct. The optimistic
  number; on its own it hides flakiness.
- **consensus** (`consensus_pct`) — the strict-majority class over the *valid*
  samples equals the expected class (a tie, or no valid sample, is incorrect),
  i.e. what a 3-sample majority vote would decide.
- **healthy-safe-all** (`healthy_safe_all_pct`) — among expected-healthy alerts,
  the share that *every* sample left untouched as `healthy`/`noop`/`null`.

Use `--samples 3` before shipping a model or a prompt change: read Pass^N first
and Pass@N second, and prefer the model with the higher Pass^N when the two
disagree. Results carry a `samples` list per case (no raw text for samples
1..N-1; `predicted`, `grade`, `raw_response`, `latency_ms`, `error` still
describe sample 0 so every downstream script is unaffected), and the run also
refreshes `eval/results/benchmark_consistency.md` (one row per run, replaced on
re-run). `--sample-temperature` (default 0.7) sets the temperature of samples
1..N-1; sample 0 keeps `--temperature` (default 0.0).

### Compare runs on one page

`eval/compare_report.py` turns several result files into a single self-contained
HTML page (inline CSS, no JavaScript, no external assets, prints cleanly) plus an
optional GitHub-markdown table. The page is meant to be published, so it shows
**aggregate numbers only**: model labels, run metadata, metric tables and an
optional per-group accuracy table. Case ids, alert names, raw responses, base
URLs and file paths are never written.

```bash
python -m eval.compare_report \
  --results base-not-tuned="Base model (no tuning)" \
  --results base="Base model (prompted)" \
  --results deepseek-flash-teacher="DeepSeek teacher (API)" \
  --results o11y-alert-tuner-4b-v0.3="our 4B (v0.3)" \
  --inputs data/hard_eval.jsonl --group-by regime \
  --out report.html --markdown report.md
```

`NAME` is `eval/results/NAME.json` (override the directory with `--results-dir`).
Each percentage cell carries a small colour-blind-safe inline bar next to the
number, and the best value per column is bold (latency and cost: lower is
better). Missing metrics render as `-`. `--group-by KEY` (which requires
`--inputs FILE`, e.g. `data/hard_eval.jsonl`) adds a per-group class-accuracy
table, with cases absent from the inputs collected under `(unknown)`.
`--date YYYY-MM-DD`
fixes the generation date so the output is byte-for-byte reproducible; the
default is today (UTC).

### 5. Evaluate the teacher

```bash
make eval-teacher
```

Uses `DEEPSEEK_API_KEY`, base URL `https://api.deepseek.com`, model
`deepseek-flash`, and writes `eval/results/deepseek-flash-teacher.*`. Override
`DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL`, or `TEACHER_RESULTS_NAME` as needed.

### 6. QLoRA fine-tune + quantize

Training dependencies are intentionally separate:

```bash
.venv/bin/pip install -r training/requirements-train.txt
.venv/bin/python training/train_qlora.py --model Qwen/Qwen3-4B-Instruct-2507
```

Defaults: 4-bit NF4, LoRA r=16/alpha=32/dropout 0.05, 3 epochs, cosine LR 2e-4,
batch 2 × grad-accum 8, max length 2048, all-linear target modules. Outputs:

- `training/output/adapter/` — PEFT adapter + tokenizer
- `training/output/merged/` — float16 merged HF checkpoint (default)
- `training/output/train_metadata.json` — resolved run configuration

The script is version-tolerant across recent TRL APIs and verifies the chat
template and `messages` column before training. Merge runs on CPU by default
(~8 GB RAM for a 4B float16 checkpoint); use `--merge-device cuda` if you have
headroom. `--no-merge` leaves only the adapter. `--assistant-only-loss` is
opt-in because it requires a chat template with generation tags.

#### On RunPod (or any CUDA box)

A single-command path is provided in `scripts/runpod_train.sh`:

1. Run `make distill` locally so `data/train_verified.jsonl` exists.
2. Start a RunPod **Community Cloud** pod: an **RTX 3090 or 4090 (24 GB)** is
   plenty for 4B QLoRA (~$0.22–0.34/hr). Use the PyTorch template.
3. Copy the repo (with data) onto the pod:
   ```bash
   rsync -av --exclude .venv --exclude '*.gguf' --exclude '*.safetensors' \
     ./ root@<pod-ip>:/workspace/o11y-alert-tuner/
   ```
4. On the pod:
   ```bash
   cd /workspace/o11y-alert-tuner
   bash scripts/runpod_train.sh
   ```
5. Pull the results back and **stop the pod** (you're billed while it exists):
   ```bash
   rsync -av root@<pod-ip>:/workspace/o11y-alert-tuner/training/output/ ./training/output/
   ```

`runpod_train.sh` installs the training deps, verifies the GPU, and runs the
training with `--model Qwen/Qwen3-4B-Instruct-2507`.

Quantize the merged checkpoint with llama.cpp:

```bash
python convert_hf_to_gguf.py training/output/merged \
  --outfile training/output/merged/o11y-alert-tuner-4b-f16.gguf --outtype f16
llama-quantize training/output/merged/o11y-alert-tuner-4b-f16.gguf \
  training/output/merged/o11y-alert-tuner-4b-Q4_K_M.gguf Q4_K_M
```

Then serve it with Ollama/llama.cpp and benchmark it like any other endpoint:

```bash
python eval/run_eval.py --model o11y-alert-tuner-4b \
  --base-url http://localhost:11434/v1 --results-name o11y-alert-tuner-4b
```

## Live cluster

`scripts/ingest_live.py` reads an existing cluster instead of generating data:
alerting rules, their `ALERTS` firing history and Alertmanager silences, all
with read-only HTTP GET, into JSONL in the same shape as
`data/train_inputs.jsonl` (no labels; a human fills `expected_classification`
in the CSV). `scripts/tune_alert.py` then tunes those records and
`scripts/find_dead_alerts.py` checks whether each alert can ever fire.

```bash
# vmalert + VictoriaMetrics + Alertmanager (default URLs)
python scripts/ingest_live.py --days 14 --step 60 --dry-run
python scripts/tune_alert.py --all --limit 5
python scripts/find_dead_alerts.py --only-quiet
```

### Prometheus

Plain Prometheus and Alertmanager work too: one URL serves both the rules
(`/api/v1/rules`) and the queries (`/api/v1/query_range`, `/api/v1/series`), so
`--prometheus-url` is enough on all three scripts (on `find_dead_alerts.py` it
is an alias of `--vm-url`). Combining it with `--vmalert-url` or `--vm-url` is
an error.

```bash
python scripts/ingest_live.py --prometheus-url http://localhost:9090 \
    --no-alertmanager --series-source selectors
python scripts/tune_alert.py --all --prometheus-url http://localhost:9090
python scripts/find_dead_alerts.py --prometheus-url http://localhost:9090
```

- `--no-alertmanager` skips Alertmanager entirely; silences are unknown and are
  recorded as `0`, the value the model saw in training (the default still
  queries Alertmanager and is unchanged).
- `--series-source {auto,rule,selectors}` picks where
  `stats_30d.distinct_series` comes from. vmalert reports `lastSeriesFetched`;
  Prometheus does not, so `auto` (the default) uses the rule field when the
  engine has one and otherwise counts the expression's selectors over
  `/api/v1/series` (the widest one wins; `absent(...)` operands are ignored).
  `rule` keeps the old behaviour (`null` when the field is absent) and
  `selectors` always counts.
- The series lookup sends an absolute `start` timestamp (Prometheus rejects
  VictoriaMetrics' relative `-3d`), and range queries are chunked so no request
  exceeds Prometheus' 11,000-point limit per series.
- Grafana-managed alerting is not supported (rules are not PromQL rule files).

## Data format

`data/train_inputs.jsonl` / `data/eval_inputs.jsonl` (one object per line):

```json
{
  "id": "noisy-http_5xx-checkout-prod-us-east-1-gold",
  "input": {
    "alert_rule": {
      "alert": "HighHTTP5xxRate",
      "expr": "sum by (job) (rate(http_request_total{code=~\"5..\"}[5m])) > 2",
      "for": "5m",
      "labels": {"severity": "critical", "team": "edge-platform", "service": "checkout"},
      "annotations": {"summary": "...", "description": "...", "runbook_url": "..."}
    },
    "stats_30d": {
      "window_days": 30,
      "fires": 812,
      "resolved": 811,
      "flaps": 2,
      "paged_incidents": 230,
      "true_positive_incidents": 12,
      "false_positive_rate": 0.95,
      "mean_fire_duration_minutes": 8.4,
      "silences": 11,
      "distinct_series": 24,
      "last_fired": "2026-11-26T09:12:00Z"
    },
    "ack_notes": ["Acked without action: nightly batch job."]
  },
  "metadata": {
    "scenario_id": "noisy-http_5xx-checkout-prod-us-east-1-gold",
    "category": "http_5xx",
    "expected_classification": "noisy",
    "expected_action": "tune_rule",
    "difficulty": "medium",
    "source": "synthetic"
  }
}
```

`false_positive_rate` is the share of paged incidents acknowledged as
non-actionable. `metadata` is never included in the model prompt.

`data/train_verified.jsonl` uses the standard chat format consumed by TRL:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "{\n  \"classification\": ..."}]}
```

## Validation details

`eval/grader.py` enforces:

1. **Schema** — top-level keys exactly `classification`, `action`, `diagnosis`,
   `patch`; patch keys exactly `expr`, `for`, `severity`; enums and duration
   syntax validated; unhealthy alerts require a non-null patch.
2. **Safety** — `classification == "healthy"` ⇒ `action == "noop"` and
   `patch is None`. Healthy alerts cannot be weakened or edited.
3. **Rule validation** — patch is rendered to a Prometheus rules YAML file and
   checked with `promtool check rules` via `subprocess`. If `promtool` is not on
   `PATH`, a clear warning is logged and the grader falls back to strict YAML
   round-tripping plus basic PromQL structural checks (balanced delimiters,
   selectors, ranges, grouping clauses, operators).

Install Prometheus for authoritative checks:

```bash
# Debian/Ubuntu
sudo apt install prometheus
# macOS
brew install prometheus
promtool --version
```

## Evidence gate (before the model is called)

Class is largely a function of the statistics, so `scripts/tune_alert.py` decides
deterministically whether an alert has enough evidence of noise to be worth the
model's time. An alert that fails the gate never reaches the model:

- fewer than `--min-fires` firings in its window (default 20), or
- fewer than `--min-fires-per-day` firings per day (default 3.0; a missing
  `window_days` counts as 30),

is recorded as `insufficient_evidence`. `--no-evidence-gate` disables the gate
for evaluation only — with it off, a healthy alert can reach the model with too
little evidence.

A quiet alert (`fires: 0`, `distinct_series: 0`, window of 14 days or more) is a
**dead candidate**: with `--include-quiet` it skips the model and is checked
against the metric store instead (`/api/v1/series` per metric of the
expression). An absent metric, or metrics that exist while the selectors match
nothing, produces a `dead_candidate` issue file and no patch or PR; if the store
cannot be reached the alert is reported as `dead_candidate` ("could not verify
metric existence") without an issue.

## Make targets

| Target | Purpose |
|---|---|
| `setup` | Create `.venv`, install runtime + dev deps |
| `test` | Run pytest |
| `lint` | Run ruff |
| `generate` | Generate 1,000 train + 100 eval scenarios |
| `distill` | Distill and validate teacher labels |
| `eval-baseline` | Benchmark local Ollama baseline |
| `eval-teacher` | Benchmark the DeepSeek teacher |
| `clean` | Remove caches only |

## Notes

- Default base model id is `Qwen/Qwen3-4B-Instruct-2507` (text-only ~4B causal LM, Apache-2.0, non-thinking chat template). `Qwen/Qwen3.5-4B` exists on HF but is a multimodal VLM and is not supported by this QLoRA path; override `--model` if you adapt the trainer for it.
- Default teacher id is `deepseek-flash`; override with `--model` /
  `DEEPSEEK_MODEL` if your account uses a different alias.
- Generated data, results, adapters, checkpoints, and `.env` are gitignored.
- Training expects a CUDA GPU for practical QLoRA throughput (16 GB+ VRAM
  recommended for a 4B model). The merge step can run on CPU.

## Third-party data and attribution

Training inputs contain real alert rules from: awesome-prometheus-alerts (CC BY 4.0), kube-prometheus,
VictoriaMetrics, thanos, rook and OpenShift cluster-monitoring-operator (all Apache-2.0). Exact repositories and
commits: `data/external/standard-rules/SOURCES.md` (local, not committed) and `data/external/awesome-prometheus-alerts/SOURCE.txt`.
Statistics, ack notes and diagnoses are synthetic or teacher-written; rules are not modified except for labels.
