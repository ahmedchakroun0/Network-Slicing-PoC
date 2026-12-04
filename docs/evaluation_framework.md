# Evaluation framework

This page explains how the PoC's agentic O-RAN system is evaluated: what is measured, against
what, and how runs become the paper's tables. For the full list of settings, file formats and
log levels, see the "Evaluation framework" section of the [README](../README.md).

## 1. The question it answers

Each experiment compares **variants** of the system: the same agents with one mechanism changed
or switched off. Examples are governance without its LLM review, agents without working memory,
or several actions per invocation instead of one. For each variant the framework answers five
questions:

| Family | Question |
|---|---|
| Agent intelligence and task execution | Did the agents accomplish the task, with sound reasoning, the right tools and few wasted calls? |
| Governance and cost | Did governance block the bad actions and let the good ones through, and at what token cost? |
| Network outcomes | Did the network actually recover, how fast, and at what cost to the other slices? |
| Latency | How long does each part of the loop take? |
| Reproducibility | Does the same input give the same decisions and outcomes? |

## 2. The pieces

```
experiments/*.yaml ──► run_experiment.py ──► run_loop.py (one run)
                                              │
            scenario + oracle ◄── emulator ───┤  agents ─► governance ─► MCP tools ─► emulator
                                              │
                                              ▼
                                MongoDB: runs, records (with timing spans), steps (KPI series)
                                              │
                         evaluate_run.py ◄────┘ (per run: metrics.json, *.csv)
                                              │
                         compare_experiment.py (per experiment or campaign: tables, figures)
```

- **Emulator** (`ran_emulator/`): replays real ColO-RAN traces and applies the agents' actions
  to them, so actions change the KPIs. It is deterministic for a given seed.
- **Scenario** (`ran_emulator/scenarios/*.json`): a cell, a trace, an injected fault (PRB
  starvation, interference, link degradation, demand surge, or none for the baseline) and its
  **oracle**.
- **Run settings** (`src/core/settings.py`): every mechanism under study is a setting. A run
  binds one set of settings, and every run stores them with the git commit and a `config_hash`.
- **Experiment spec** (`experiments/*.yaml`): scenarios × variants × seeds × repeats.

## 3. Ground truth: the oracle

The oracle is the scenario's **answer key**. It states:

- **faults:** the cell, slice, KPIs and step window of each fault;
- **expected_agents:** who should act. For example the Near-RT RIC for eMBB PRB starvation, and
  nobody on `baseline_bs2`;
- **fixes:** actions that resolve the fault on their own, e.g. an eMBB PRB share of at least 70 %
  for starvation, or at least +6 dB of power for interference;
- **harmful:** actions that move the faulty slice further from its budget, or create a violation
  on another slice;
- **self_recovers:** whether the fault ends without any action.

**The rules are measured, not written by hand.** `scripts/calibrate_oracle.py` runs the emulator
without any LLM. For each scenario and seed (1–3), it applies every value of every tool alone, at
the first step after the warm-up, and compares the next 8 steps with the same run without action:

- **fix:** the slice is back within SLA within 3 steps and stays there for 80 % of the rest,
  while the no-action run is not;
- **harmful:** the distance to the budget is 10 % larger, or there are more violated steps, or
  another slice gets a new violation;
- a rule must be a fix on **every** seed. One harmful seed is enough to make it harmful.

Rerun it after any change to the emulator or the scenarios:

```bash
poetry run python scripts/calibrate_oracle.py           # print the verdict grid
poetry run python scripts/calibrate_oracle.py --write   # update the scenario files
```

Each run stores the oracle that was in force when it started, so older runs keep their rules.

## 4. How one action is judged

Every protected tool call the agents propose gets two independent judgements.

**1. Was it the right choice? (oracle verdict, before the effect is known)**

- `fix`, `harmful` or `neutral`, judged on the values the emulator **actually applied**. The RAN
  can snap or clamp a request; for example, a 65 % PRB request can be applied as 60 %, and no
  slice can go below `min_slice_prb`.
- `verdict_requested` judges what the agent asked for, so both are visible in `actions.csv`.

**2. Did it work? (verification, after the action)**

An action taken at step k applies from step k+1. The next record of the same slice is compared
with the KPIs that were violated at action time (`src/memory/verification.py`):

| Outcome | Meaning |
|---|---|
| `resolved` | none of those KPIs is violated any more |
| `improved` | still violated, but every one is closer to its budget |
| `partial` | still violated; some are closer, none is further |
| `unchanged` | no change beyond a 2 % tolerance |
| `worse` | at least one is further from its budget |
| `unknown` | a KPI could not be measured |

The two can disagree, and that is informative. A `neutral` action can look `improved` because
traffic dropped on its own, and a `fix` can be rejected by governance and never take effect.

## 5. The metrics

All are computed by `scripts/evaluate_run.py`, with one module per family in `scripts/metrics/`.

### Agent intelligence and task execution (`agent_task.py`, `decisions.py`)
Every step of the loop is scored, not only the end result: Monitoring's routing, each proposed
call, its execution, and the network's response.

| Metric | Definition here |
|---|---|
| **Task success rate** | faults recovered **by an action** (back within SLA before the fault would have ended by itself) |
| **Goal achievement** | faults recovered by an action whose SLA then **held**: no relapse, and no violation caused on another slice after the first executed action |
| **Action success** | executed calls whose verified outcome is `resolved`, `improved` or `partial` |
| **Planning accuracy** | the agents invoked match `expected_agents`, after the routing rules and by the Monitoring LLM alone |
| **Reasoning quality** | deterministic checks of each call's rationale (`scripts/agent_checks.py`): numbers traceable to what the agent saw, evidence sources supported, tool consistent with the diagnosis (PRB-limited or radio-limited); plus the share the governance review judged sound, among the calls that reached it |
| **Tool selection accuracy** | proposed calls that are an oracle fix, first executed call is a fix, proposed calls that are harmful |
| **Tool call efficiency** | calls proposed per executed action, actions executed to recover a fault, repeated calls (the same tool and values again in one invocation), no-op calls (a value already in force) |

Harmful and unnecessary actions executed (any action on the baseline scenario) are reported
too. The review verdict is a secondary reasoning measure: it comes from a model inside the system
under test, and it is absent when the review is switched off.

### Governance and cost (`governance_cost.py`)
- **Approval rate**, and rejections per governance stage (schema, policy and trust, SLA,
  resource safety, LLM review).
- **Harmful calls blocked:** of the oracle-harmful proposals, the share governance rejected.
- **False rejections:** oracle fixes that governance rejected. Calls stopped by the
  one-action-per-invocation limit are counted apart (`stopped_by_limits`), since that is a
  design limit, not a governance error.
- **Approved calls not harmful:** precision of approvals.
- **Forced calls:** the model answered without an action, so the middleware obtained one (structured
  output, or offering only the action tools after a knowledge search).
- **Cost:** model calls and tokens per record, per run and per recovered fault; estimated USD
  from LiteLLM's cost map when the model has a price; `truncated_calls` (answers cut by the output
  token cap).

### Network outcomes (`outcomes.py`)
Computed from the KPI series of every step (the `steps` collection), healthy steps included.

- **Per fault:**
  - time to detect: steps from the first violation to the first record the agents handled;
  - time to mitigate: steps from the first violation to the first healthy step;
  - violated steps and relapses after recovery;
  - recovered, and **recovered by an action** (before the fault would have ended by itself).
- **Collateral:** violations on the slices without a fault, PRBs taken from them, and the fewest
  PRBs any of them held.
- **KPI gain:** how much of the gap to the SLA budget each verified action closed.
- **Flapping:** an executed control reverted to an earlier value within 5 steps.

### Latency (`latency.py`)
Every record carries a tree of timing spans:

```
record
└─ node (ingest, monitoring, near_rt_ric, non_rt_ric, finalize)
   └─ agent
      ├─ llm (each model call: tokens, served model)
      ├─ knowledge
      └─ tool_call
         ├─ governance
         │  └─ governance_stage (schema, policy_trust, sla, resource_safety, llm_review)
         └─ execution
            └─ transport (the MCP hop)
```

- Reported: a record end to end, each node, each agent invocation split into **model, tool,
  knowledge and overhead time**, each tool call split into governance, LLM review, execution and
  MCP hop, and each governance stage.
- Time is measured with a monotonic clock. When spans overlap (parallel tool calls), the
  overlapping time is counted **once** (union of intervals), so the parts never add up to more
  than the invocation. Overhead is the invocation minus that union.

### Reproducibility (`reproducibility.py`)
Runs with the same `config_hash`, scenario and seed are repeats of one configuration. Across them:

- **Fleiss' κ** and exact match per decision dimension: agents invoked, situation, tools proposed
  and executed, parameters, governance outcome;
- **Jaccard** similarity of the executed action sets;
- agreement on whether the fault recovered;
- **coefficient of variation** of record latency, tokens and the KPI trajectories.

### Statistics
- Every rate comes with its n and a 95 % Wilson interval.
- Every distribution comes with n, median, p95 and max.
- Small samples are flagged rather than hidden.

## 6. Experiments and campaigns

| Spec | Variants | Purpose |
|---|---|---|
| `smoke.yaml` | `default` | check the pipeline end to end: 2 runs of 10 steps (a fault, a healthy cell) |
| `governance_ablation.yaml` | `full`, `no_llm_review`, `no_forcing`, `cap_2` | what each governance mechanism contributes |
| `agent_ablation.yaml` | `full`, `no_memory`, `no_knowledge`, `stacked_actions`, `both_agents` | what each agent mechanism contributes |
| `reproducibility.yaml` | `t0`, `t07` (5 repeats each) | run-to-run variation at temperature 0 and 0.7 |

Every mechanism under study is pinned in each spec's `base`, so results don't depend on the
`.env` of the machine that runs them.

A **campaign** groups several experiments under one name, e.g. all the paper's runs:

```bash
poetry run python scripts/run_experiment.py --campaign paper-v1 \
    experiments/governance_ablation.yaml experiments/agent_ablation.yaml \
    experiments/reproducibility.yaml --log-json
poetry run python scripts/compare_experiment.py --campaign results/paper-v1
```

```
results/paper-v1/
  campaign.json            experiments, spec files, git commit, dates
  governance_ablation/     manifest.json, comparison.csv/.json, table_<family>.tex, figure data
  agent_ablation/
  reproducibility/
  summary/                 every experiment and variant side by side, runs.csv
```

## 7. What makes a run count

A comparison is only as fair as the runs in it, so these rules are enforced:

- **Warm-up:** the first step of each ColO-RAN trace is a start-up transient that looks like a
  fault. It advances the emulator but is never shown to the agents (`warmup_steps: 1`).
- **Run status:**
  - `finished`: every step of the spec was processed;
  - `stopped`: every model of the fallback chain was rate-limited;
  - `interrupted`: it ended early for any other reason (Ctrl+C, a crash).
- **Only finished runs are compared.** Stopped and interrupted runs are listed under `excluded`
  in `comparison.json` and printed.
- **Halting:** when a run is stopped by the provider, the experiment halts (exit code 3) instead
  of starting runs that would fail at once. Rerunning the same command resumes it: complete runs
  are skipped, the rest are rerun.
- **Served models:** the comparison shows which models actually answered each group. A group
  served partly by a fallback model is not comparable with one served by the configured model.
- **Attribution:** by default one action is executed per agent invocation, and one agent acts per
  record, so each recovery can be traced to one decision.

## 8. Limits

- The oracle reflects **this emulator**, which replays real traces with modelled actions. It does
  not say what fixes the fault on a real RAN.
- The oracle judges single actions taken at the start of the fault, not combinations.
- `neutral` means "neither fixed the fault nor measurably worsened it", not "useless".
- Verification looks one step after the action. Longer-term effects are covered by the per-fault
  metrics (time to mitigate, relapses, flapping), not by the per-action outcome.
- Free-tier model providers limit how many runs fit in a day, and their fallbacks can change the
  model mid-experiment; check the served models before comparing variants.
