# Evaluation Findings — LLM Agentic RIC vs Heuristic Baseline

_Decision log and results for the network-slicing PoC. Updated 2026-12-08._

This document records **what we compared, the decisions we made, and what the
runs showed**, so the reasoning behind the numbers is not lost between sessions.
It is a lab notebook, not a paper section — every claim here is caveated with its
sample size and the known non-determinism of the models.

---

## 1. What is being compared

Two **RIC controllers**, each driving the same emulated O-RAN slicing loop:

| | Decision logic | Monitoring routing | Governance review |
|---|---|---|---|
| **LLM** (`ric_controller=llm`) | gpt-oss-120b agents choose and parameterise the action | LLM (gpt-oss) | LLM (Llama-3.3-70B) |
| **Heuristic** (`ric_controller=heuristic`) | rule-based: deterministic PRB/tool choice | **LLM (gpt-oss)** | **LLM (Llama-3.3-70B)** |

**Only the RIC decision is swapped.** Monitoring routing and governance review
stay on LLMs in both arms so the comparison isolates the controller (see
`RunSettings` docstring in `src/core/settings.py`). This is why the "heuristic"
run still consumes LLM tokens and still hits the Llama rate limit.

**Models / infra:** Azure Foundry open-weight models via a LiteLLM gateway
(`:4000`). Agents = gpt-oss-120b (100k TPM). Reviewer = Llama-3.3-70B (**20k TPM**,
the subscription hard quota on Azure for Students — not raisable). A2A transport.

---

## 2. Decisions made (and why)

### D1 — Agents may hold (abstain); removed "act rather than abstain"
`prompts/near_rt_ric.txt`, `prompts/non_rt_ric.txt`. Added a **"When to hold"**
section: hold when the slice is at its PRB ceiling, when `prb_utilisation` is well
below 1 under a throughput violation (not PRB-limited), or when the last two
actions on the slice did not improve the KPI. `base_ric.py` now logs a hold as a
valid `no_action` outcome, not a warning.
**Why:** the LLM was thrashing — looping actions after the fault was already
fixed. On embb_prb_starvation this cut records 163→10, reversals 28→0, worse
47→2, tokens 2.67M→183k.

### D2 — PRB tool returns feedback instead of silently capping
`ran_emulator/engine.py set_prb` now reports `changed`, `capped`, and
`max_grantable_pct`. The applied split is **byte-identical** (reporting-only), so
oracle calibration and the heuristic are unaffected. Lets the agent see when a
call cannot move anything (already at ceiling) and hold instead.

### D3 — Neutral monitoring routing (removed Near-RT bias)
`prompts/monitoring.txt`. Replaced the "escalation ladder" (Near-RT default →
escalate to Non-RT) with a **symmetric** description by function/timescale
(near_rt = fast, short-term, effect may fade; non_rt = slower policy change meant
to last). The agent judges from the violation + working memory; holding is
allowed.
**Why:** the prescriptive version (a) exposed implementation details and
(b) biased selection toward one agent. We want to **measure** the agent's routing,
not prescribe it. Result: routing accuracy held up (0.88–0.91), so removing the
bias did not break routing. But better routing did not mean a better outcome:
the one run on the old prompt (3a′) had routing accuracy 0.20 and the best
interference outcome.

### D4 — Rate-limit wait in the gateway (latency kept visible)
`litellm_config.yaml`: reviewer `tpm: 20000`, `num_retries: 5`,
`respect_retry_after: true`, `allowed_fails: 3`, `cooldown_time: 60`. On a Llama
429 the gateway now **waits out the per-minute reset and retries** instead of
crashing the run. The wait lands in the **governance latency**, not a hidden sleep
— so the rate-limit cost is still measured, by design.
**Why:** the heuristic interference run previously crashed at step 44 on a Llama
429. After this change it completed all 300 steps, 0 failed calls.

### D5 — Infeasible slice policy returns feedback instead of crashing
`ran_emulator/engine.py set_policy`. A `min_prb_ratio_pct` within the allowed
range (so governance approves it) that no PRB split can satisfy alongside the
other slices' guaranteed minimums used to raise → the RIC agent errored → the
record was marked `failed`. It now returns an unchanged result flagged
`applied=False, feasible=False` with `max_grantable_pct` and a note (same idea as
D2). Successful results are tagged `applied=True, feasible=True`.
**Why:** in `embb_demand_surge_severe-llm` the LLM asked for
`min_prb_ratio_pct=80` at the surge peak, and **16 eMBB records failed**. The
failed calls changed nothing in the network (the error came before any state
change), so that run's trajectory is still valid; only 16 decision records are
missing. Regression test:
`tests/emulator/test_emulator_engine.py::test_in_range_but_infeasible_policy_is_rejected_with_feedback_not_raised`.

### D6 — General heuristic baseline (can solve every fixable scenario)
`agents/heuristic_ric.py`. The original heuristic only knew one cause (a PRB
shortage) and three tools (PRB, QoS priority 4, PRB policy), so radio faults
were out of its reach by construction: on `urllc_link_degradation` its only
moves were QoS 4 (delay still 12.2 ms vs a 10 ms budget) or a no-op policy. A
baseline that cannot solve a scenario is a strawman, so the rules now diagnose
the cause from the same telemetry the LLM sees, with no scenario-specific rule:

| Diagnosis | Action |
|---|---|
| CQI ≤ 6 (link fell to QPSK), only delay violated, slice not saturated | link adaptation: MCS offset −2, BLER 0.01 |
| CQI ≤ 6, any other case | power +6 dB (the envelope maximum) |
| Radio fine, throughput violated, PRB-limited | more PRB (unchanged rule) |
| Radio fine, delay-only, or no PRB left | scheduling priority 3 (was 4) |
| Non-RT, radio degraded | hold: a PRB policy cannot fix a radio problem |
| The chosen control is already in force | hold, with a reason |

The heuristic can now **hold** (no tool call → `no_action`), like the LLM; before
it always proposed, which is why it flooded the reviewer.
**Offline check** (emulator + real SLA analysis + rules, all violations routed to
Near-RT, no governance; violation steps in the fault window, no action → rules):
starvation 299→2, starvation_pf 299→1, embb_demand_surge 120→5,
urllc_link_degradation 90→1, cell_interference 90→2, multislice URLLC 90→2
(eMBB unfixable, as the oracle says), severe surge 120→120 with 1 action and
then holds, cell_outage self-recovers.
**Known limitation:** `embb_prb_starvation_bs4` and `two_cell_embb_starvation`
stay unsolved (299). The bs4 traces are non-monotonic: eMBB with 30 PRB meets the
SLA (4.16 Mbps) but with 36 PRB does not (3.14 Mbps), so a proportional "more
deficit → more PRB" rule overshoots past the good share and cannot step back.
Not tuned away on purpose (that would be teaching to the test); the LLM, which
sees past outcomes, could in principle back off.
**Tuning risk, to state in the paper:** priority 3 and the link-adaptation values
fall inside the oracle's fix ranges; they were chosen from standard practice
(priority 3 = high, URLLC BLER ≤ 1 %), but a reviewer may ask.
**Consequence:** every heuristic run before D6 (3a–3c) used the old rules and
must be re-run for a matched comparison. Tests: `tests/test_heuristic_baseline.py`
(13, incl. one per rule and the holds).

---

## 3. Results

Six scenarios, each as an LLM + heuristic pair. All runs: a2a transport,
`governance_llm_review=true`, `forced_tool_calls=false`, `knowledge_search=false`,
temp 0, 300 steps, none stopped early, 0 failed records except
`embb_demand_surge_severe-llm` (16, see D5).

> **Heuristic version.** 3a–3c were run with the original PRB-only heuristic
> (before D6); 3d–3f with the general one. Re-run the 3a–3c heuristic arms before
> comparing scenarios against each other.

### 3a. cell_interference_multislice (compound, radio-interference fault)

Matched pair — both full runs, both on the neutral prompt + post rate-limit fix.
Runs: `cell_interference_multislice-llm2`, `...-heuristic2`.

| Metric | **LLM** | **Heuristic** | Better |
|---|---|---|---|
| Violation records | 284 | 272 | — |
| Routing accuracy | **0.913** | 0.879 | LLM |
| Governance approval | **74.6%** (103/138) | 22.8% (62/272) | LLM |
| Proposals per executed action | **1.37** | 4.39 | LLM |
| Reversals (thrashing) | **10** | 21 | LLM |
| Fault recovered **by action** | **1/2** | 0/2 | LLM |
| Action precision | **0.44** | 0.31 | LLM |
| Resolved rate | 3.0% | 1.6% | ~tie (both low) |
| **KPI gain (mean)** | **−0.567** | +0.002 | **Heuristic** ⚠️ |
| **Harmful tool choices** | **32** | **0** | **Heuristic** ⚠️ |
| Executed → "worse" | 50/101 | 19/62 | Heuristic |
| Input tokens | 2.95M | 2.32M | ~even per record |
| Mean latency / record | 17.8 s | 13.9 s | Heuristic |

**Harm drivers (LLM, mean KPI gain by tool):** `adjust_link_adaptation` −1.24
(19×), `optimize_scheduler` −0.99 (13×), `update_slice_resource_policy` −0.48
(42×). The LLM's own diagnosis was `"unclear"` on 72/138 records — this is a
**radio-interference** fault, not a PRB shortage, and it **clears on its own**
(~91 steps). The heuristic "recovered" both faults only because they self-cleared
(`recovered_by_action` = 0); it did nothing effective but also nothing harmful.

#### 3a′. The first pair (`-llm`, `-heuristic`) and what changed

The first interference pair ran **before D3 and D4**. The monitoring prompt still
had the Near-RT-first escalation ladder ("Near-RT is the default; escalate to
Non-RT after non-improving outcomes").

- **`-heuristic` is not usable.** It crashed at step 44 on a Llama 429 (the
  reason for D4), after 43 violation records, and used the old heuristic.
- **`-llm` is a complete run.** All 300 steps ran, 0 failed and none stopped. It
  has only 98 violation records because it **left no damage after the fault**.
  It was not cut short. An earlier note in this session said it was, which was
  wrong.

LLM run 1 (old routing prompt) vs LLM run 2 (neutral prompt, the run in the 3a table):

| Metric | **LLM1** (old prompt) | **LLM2** (neutral, 3a) | Heuristic2 (3a) |
|---|---|---|---|
| Violation records | **98** | 284 | 272 |
| eMBB violation steps in fault / **after fault** | 90 / **0** | 90 / **180** | 90 / 2 |
| URLLC violation steps (last one) | 6 (step 45) | 7 (step 43) | 90 (step 119) |
| MTC violation steps | 2 | 7 | 90 |
| Faults recovered (by action) | **2/2 (1)** | 1/2 (1) | 2/2 (0) |
| Violation steps per fault (mean) | **48** | 138.5 | — |
| Routing accuracy (oracle = near_rt) | 0.20 | **0.91** | 0.88 |
| Monitoring → near_rt / non_rt | 21 / 77 | 259 / 222 | 238 / 246 |
| Proposals / executed | **34 / 26** | 138 / 101 | 272 / 62 |
| Executed after the fault ended | **0** | 61 | 1 |
| **Harmful tool choices** | **0** | 32 | 0 |
| **KPI gain (mean)** | **+0.19** | −0.57 | +0.002 |
| Action precision | **0.69** | 0.44 | 0.31 |
| Resolved rate | **15.4 %** | 3.0 % | 1.6 % |
| Reversals | **1** | 10 | 21 |
| Input tokens | **1.00M** | 2.95M | 2.32M |
| Mean latency / record | 14.9 s | 17.8 s | 13.9 s |

**What LLM1 did.**
- Near-RT acted first (steps 30–39). It tried PRB, power, QoS and the scheduler.
- **URLLC was fixed at step 45** by QoS priority 2 (after a URLLC PRB raise to 30 %).
- On eMBB, monitoring escalated to Non-RT after Near-RT outcomes read "worse".
  Non-RT set eMBB policy minimums of 60–72 % and then **mostly held**: 77
  invocations, 12 proposals.
- It set the scheduler back to round_robin at step 46.
- It took **no action after step 94**.
- When the interference ended at step 120, eMBB was back to 36 PRB on
  round_robin, and the SLA held for the remaining 180 steps.

**What LLM2 did.**
- Routed to Non-RT first, it gave **URLLC a policy guarantee (min 30–34 %)**
  that squeezed eMBB from 36 to 24 PRB.
- From step 122 it ran **waterfilling** and kept acting after the fault (61
  executed actions, including link adaptation +2/+3).
- It never reverted the URLLC guarantee or the scheduler.
- eMBB ended the run at 24 PRB on waterfilling, with delay around 400–500 ms, in
  violation for every step after the fault.
- The oracle cannot see this: its `harmful` list covers the fault window only
  (O6).

**Findings.**
1. **The routing-accuracy metric and the outcome disagree.** LLM1 scored 0.20
   and had the best outcome of all three runs. LLM2 scored 0.91 and was worst
   after the fault. Mis-routing to Non-RT cost LLM1 little because Non-RT held.
   Routing accuracy alone is not evidence of a better controller.
2. **The 3a damage is lasting, not in-fault.** Inside the fault window both LLM
   runs have 90 eMBB violation steps, as the interference forces. The whole
   difference is the 180 post-fault steps LLM2 caused. It matches the 3c
   scheduler and 3d URLLC-guarantee patterns: **the LLM does not undo its own
   changes**.
3. **LLM1 vs LLM2 differ in more than the prompt.** gpt-oss is non-deterministic
   at temp 0, and n = 1 per arm. LLM1 does not prove the old prompt is better.
   It does show the controller *can* handle this scenario well, so 3a's verdict
   depends on the run (O2).
4. **LLM1 beats the old heuristic here**: both faults recovered, URLLC fixed by
   action in 15 steps (the heuristic never fixed URLLC or MTC), no harmful
   choices and positive KPI gain. It also beats the 3a LLM2 on every outcome
   metric.

### 3b. embb_prb_starvation (single-slice PRB starvation)

Runs: `embb_prb_starvation-llm2` (post hold-rule fix), `...-heuristic`.
**Caveat: tiny samples** (controllers diverge, so record counts differ) — treat
as directional only.

| Metric | **LLM** | **Heuristic** |
|---|---|---|
| Violation records | 10 | 2 |
| Routing accuracy | 1.0 | 1.0 |
| Governance approval | 83.3% (10/12) | 100% (2/2) |
| Resolved rate | 40% | 50% |
| Fault recovered by action | 1/1 | 1/1 |
| Reversals | 0 | 0 |
| **KPI gain (mean)** | **−0.356** | **+0.524** |
| Harmful tool choices | 2 | 0 |
| Input tokens | 151k | 8.6k |

Same pattern, smaller scale: the LLM routes and recovers correctly but carries a
negative mean KPI gain from a couple of harmful actions; the heuristic is
conservative and clean on this simple fault.

### 3c. embb_demand_surge_severe (restraint case: no action can help)

eMBB demand ×2.5 on bs2 from step 30 to 150. **By design no control fixes it**:
the oracle has `fixes: []`, `harmful: []`, `agents: []`, `self_recovers: true`.
The ideal controller holds, causes no harm, and the violation ends when the surge
ends (step 150). Routing accuracy is meaningless here: with `agents: []` every
routing counts as correct.

Two LLM runs exist. **LLM1** (`embb_demand_surge_severe-llm`, before D5) is the
better one. **LLM2** (`...-llm2`, after D5, 0 failed) is shown for spread.
Heuristic: `...-heuristic`.

| Metric | **LLM1 (best)** | LLM2 | **Heuristic** |
|---|---|---|---|
| eMBB violation steps during surge (30–149) | 120 | 120 | 120 |
| **Violation steps after surge ends** | **14** | 113 | **2** |
| Last violation step | 163 | 299 (never ended) | 151 |
| Mean eMBB queueing delay, steps 155–210 | 35 ms | 198 ms | 4 ms |
| Proposals | 54 | 71 | 122 |
| Governance approval | 63% | 63% | 7.4% |
| Actions executed (real) | 22 (+12 crashed, pre-D5) | 45 | 9 |
| Executed during surge, all "unchanged" | 17 | 23 | 8 |
| Executed after surge | 5 | 22 | 1 |
| Outcomes "worse" | 2 | 9 | 0 |
| Scheduler changes | 6 | 5 | 0 |
| Failed records | 16 (bug, D5) | 0 | 0 |
| Input tokens | 1.02M | 1.91M | 0.75M |
| Mean latency / record | 17.8 s | 16.7 s | 9.8 s |

**What decides it: a scheduler change left in place.** After step 150, PRB share
(36) and throughput (~4.2 Mbps) are the same in every run. The difference is the
scheduler. The heuristic never touches it (round_robin, queueing delay 1–15 ms).
Both LLM runs switched eMBB's cell to waterfilling during the surge, where it
could not help. Under the waterfilling traces, queueing delay stays above the
100 ms budget after the surge. LLM1 switched to proportional_fair at step 163 and
the violation ended. LLM2 stayed on waterfilling and stayed in violation to the
end of the run, chasing queueing delay with 16 link-adaptation calls (MCS offset
swinging between −3 and +3).

**Restraint.** No LLM run held during the surge: 17 and 23 executed actions, all
"unchanged", although the hold rule says to stop after two non-improving actions.
Monitoring alternates between Near-RT and Non-RT on the same slice, and each agent
appears to count only its own earlier actions.

**Governance asymmetry.** The heuristic *proposed* more than twice as much as the
LLM (122 vs 54), but the reviewer rejected 113 of its 117 policy proposals, so its
restraint comes from governance, not from the controller. The LLM's well-argued
proposals pass review (63%) even when they are futile. The reviewer judges whether
the reasoning is sound, not whether anything can help.

**Metric gap.** The oracle's `harmful` list is calibrated over 8-step windows
during the surge, when everything is already saturated, so `tool_choice_harmful`
reads 0 for every run. A change whose damage only shows after the cause clears
is invisible to it. Here it only shows in violation steps after the fault ends.

**Verdict (3c).** Heuristic wins, even against the best LLM run: 2 vs 14
violation steps after the surge, 9 vs 22 actions, no "worse" outcomes, a quarter
fewer tokens, and about half the latency. Best-of-two flatters the LLM: LLM2
doubled the violation time. This is the restraint failure the scenario was built
to expose.

### 3d. urllc_link_degradation (one slice's radio link degrades)

URLLC's link loses 8 dB from step 30 for 90 steps; link adaptation lags, HARQ
retransmissions push URLLC queueing delay over its 10 ms budget. Oracle: the
**only** fix is `adjust_link_adaptation` on URLLC with MCS offset ≤ −2 or target
BLER ≤ 0.02; more PRB for URLLC, a URLLC policy minimum ≥ 30 %, waterfilling, a
negative power offset or handover margin ≤ 0 are harmful. Checked in the
emulator: offset −2 / BLER 0.01 → 0.8 ms; QoS 4 → 12.2 ms; PRB 40 % → 11.7 ms;
power +6 → 12.2 ms; offset −1 → 13.7 ms (all still violating).
Runs: `urllc_link_degradation-heuristic` (general heuristic, D6),
`urllc_link_degradation-llm`.

| Metric | **Heuristic** | **LLM** | Better |
|---|---|---|---|
| URLLC fault recovered by action | ✅ | ✅ | tie |
| Steps to fix | **1** | 20 | Heuristic |
| First action was the fix | ✅ link adaptation −2 | ❌ harmful URLLC policy | Heuristic |
| Routing correct | 1/1 | 16/20 | Heuristic |
| **Violation records it caused on other slices** | **0** | **269** (eMBB) | Heuristic |
| Harmful actions executed | 0 | 11 | Heuristic |
| Reversals | 0 | 12 | Heuristic |
| Mean KPI gain | +1.0 | −1.02 | Heuristic |
| Proposals / executed | 1 / 1 | 144 / 108 | Heuristic |
| Actions that helped (precision) | 1/1 | 42/108 | Heuristic |
| Rejected by governance | 0 | 36 (31 resource safety, 3 review, 2 call limit) | — |
| LLM calls / input tokens | 2 / 4.3k | 833 / 3.07M | Heuristic |
| Processing time / mean latency per record | 0.2 min / 9.5 s | 83 min / 17.3 s | Heuristic |
| Mean governance review | 2.1 s | 1.3 s | LLM |

**Heuristic:** one diagnosis (CQI ~4, delay only, utilisation 0.83), one action
(offset −2, BLER 0.01), resolved the next step; the PRB split never moved
(eMBB 36 / URLLC 11 / MTC 3).

**LLM, step by step:**
1. Step 30: monitoring routed the first URLLC violation to **Non-RT**, whose only
   tool is the PRB policy. It set URLLC min 30 % / max 40 % — oracle: harmful —
   and governance approved it (in range, reasoning sound).
2. Step 31: to honour the guarantee the split moved to eMBB 24 / URLLC 17 /
   MTC 9. eMBB fell from 4.1 to 3.0 Mbps, queueing delay 5 → ~390 ms, and stayed
   in violation for the rest of the run.
3. Steps 31–48: more URLLC policy (min 34 %), QoS and scheduler changes. At
   step 47 it proposed the right fix but hit the 2-calls-per-invocation limit
   after two rejected QoS proposals.
4. Step 49: link adaptation −2 / BLER 0.005 → **resolved** (the heuristic's fix).
5. Steps 50–299: ~100 actions on eMBB — link adaptation offsets from −3 to +5,
   PRB 55–60 % (all "worse": the URLLC floor blocks them), eMBB policy minimums
   (31 rejected by resource safety as infeasible next to the URLLC floor),
   scheduler flips. It **never reverted the URLLC policy** that caused the eMBB
   violation, even after URLLC recovered (49) and the link recovered (120).

**Findings.**
- The LLM **can** find the right radio fix (step 49): link adaptation is used
  correctly here, unlike in interference (3a), where it was the main harm driver.
- **Self-inflicted collateral it does not trace back.** The eMBB violation was
  caused by its own URLLC policy, visible in working memory (`cell_actions`), but
  it treated eMBB as a separate problem. Same failure as the scheduler in 3c: a
  change it made stays in force and keeps hurting.
- **Governance caught the follow-ups, not the first harm.** It approved the
  harmful URLLC guarantee, then correctly rejected the infeasible eMBB policies.
  The deterministic `resource_safety` stage did most of the blocking (31).
- **Routing is a coin flip with a large effect.** The step-30 record was
  identical in both runs (no action before it). The same monitoring LLM sent it
  to Near-RT in the heuristic run and to Non-RT in the LLM run, and that choice
  decided most of the outcome. A repeat of each arm is needed to separate routing
  luck from controller quality.
- Both controllers leave their URLLC change in force after the link recovers
  (heuristic: offset −2 stays). No SLA impact here, but neither undoes it.

**Verdict (3d).** Heuristic, clearly: 1 action and 1 violation step vs 108
actions, 20 URLLC violation steps and 269 eMBB violation records it caused, at
~700× the tokens. This is the first comparison where both controllers can solve
the fault, so it is a fair one.

### 3e. embb_demand_surge (eMBB demand ×1.2, fixable)

Runs: `embb_demand_surge-llm`, `...-heuristic` (general heuristic). eMBB demand
rises ×1.2 from step 30 to 150; only eMBB queueing delay is violated. Oracle fixes:
eMBB QoS priority ≤ 3, or power ≥ +2 dB. More PRB cannot fix it (even the largest
recorded eMBB split, 42 PRB, is too small).

| Metric | **LLM** | **Heuristic** | Better |
|---|---|---|---|
| Violation records | **10** | 54 | LLM |
| Fault recovered by action | ✅ (step 49) | ✅ (step 82) | both |
| Time to mitigate | **19 steps** | 52 steps | LLM |
| Proposals / executed | 9 / 6 | **2 / 2** | Heuristic |
| Actions before the fix | 5 | 1 | Heuristic |
| Harmful tool choices | 0 | 0 | tie |
| Executed → "worse" | 1 (PRB 80 %) | 0 | Heuristic |
| KPI gain (mean) | +0.33 | +0.51 | Heuristic |
| Violation steps after the fault | 0 | 0 | tie |
| Routing accuracy | 0.70 | 0.89 | Heuristic run |
| Input tokens | **105k** | 142k | LLM |
| Mean latency / record | 24.0 s | **10.3 s** | Heuristic |

**What happened.**
- **LLM.** Non-RT tried eMBB policy minimums of 70–80 %. Near-RT then tried
  priority 4, PRB 80 % (worse), and priority 3 at step 49, which fixed it. It took
  some trial and error, but nothing harmful and nothing was left behind.
- **Heuristic.** Non-RT set an eMBB minimum of 72 % at step 30. That equals
  eMBB's current share, so nothing changed. Non-RT then held on every record,
  correctly, because the policy was already in force. Near-RT applied priority 3
  at step 82 and fixed the fault in one action.
- **Why it took 52 steps.** Monitoring selected *both* RICs on most records. With
  `one_agent_per_record` ([agents/record_workflow.py](../agents/record_workflow.py)),
  only Non-RT runs then. Near-RT ran only on records where monitoring picked it
  alone; step 82 was the first.

**Verdict (3e).** LLM on outcome (10 vs 54 violation records, 19 vs 52 steps to
mitigate). The heuristic was cleaner per action (one wasted action against the
LLM's four, no "worse" outcome), but its delay came from routing, not its rules
(O9). This is the first scenario where the LLM left no lasting damage behind.

### 3f. cell_interference (−6 dB cell SINR, fixable by power)

Runs: `cell_interference-llm` (re-run with `--force` after an interrupted first
attempt), `...-heuristic` (general heuristic). Interference lowers bs2's SINR by
6 dB from step 30 to 120. eMBB loses throughput and delay. The only fix is power
+6 dB, which compensates the loss exactly. Harmful: power ≤ −4 dB.

| Metric | **LLM** | **Heuristic** | Better |
|---|---|---|---|
| Violation records | 107 | **92** | Heuristic |
| Fault recovered by action | ❌ (self-cleared at 120) | ❌ (self-cleared at 120) | tie |
| Fix proposed | 0/44 (power +1, +2, +4 only) | 0/2 | tie |
| Violation steps after the fault | 17 | **2** | Heuristic |
| Proposals / executed | 44 / 31 | 2 / 1 | — |
| Executed → "worse" | 16 | 0 | Heuristic |
| Harmful tool choices | 0 | 0 | tie |
| KPI gain (mean) | −0.01 | +0.93 (1 action, after the fault) | — |
| Reversals | 3 | 0 | — |
| Governance rejections | 13 (10 resource_safety, 3 review) | 1 (review) | — |
| Routing accuracy | 0.82 | 0.78 | ~tie |
| Input tokens | 1.00M | **0.22M** | Heuristic |
| Mean latency / record | 23.6 s | **7.8 s** | Heuristic |

**Why the heuristic did nothing.**
- Monitoring selected Non-RT on *every* heuristic violation record: alone 20
  times, together with Near-RT 72 times.
- With `one_agent_per_record` only Non-RT ran. Non-RT correctly held, since CQI
  dropped from 8 to 5, a radio fault that a PRB policy cannot fix (D6).
- Near-RT, whose rule is power +6 dB, never got a turn. Offline the same rule
  fixes this fault in 2 steps.
- Its only action was a Non-RT policy at step 120, after the fault ended.

**Why the LLM did not fix it.**
- It cycled through policy minimums (70–80 %), PRB 78–80 %, QoS priority 1–4, the
  scheduler (waterfilling twice) and link adaptation. Most of this was "worse" or
  "partial".
- **Governance blocked the right direction.** Near-RT proposed power +2 dB at
  steps 60 and 77. Both times the reviewer rejected it as "action does not match
  the objective", because the monitoring objective said to increase the PRB
  allocation. Neither the oracle nor `false_rejections` counts this: +2 dB is
  below the oracle's +6 dB fix threshold.
- Approved power steps came late and too small: +1 dB (step 85), +2 dB (step 115)
  and +4 dB (step 118). It never tried +6 dB.
- It left waterfilling in force after the fault, giving 17 post-fault delay
  violations. At step 136 it **switched back to round_robin** and the slice
  recovered. This is the first time in any scenario that the LLM undid its own
  harmful change.

**Findings.**
1. **Routing blocks the heuristic's Near-RT**, now in two scenarios (3e, 3f).
   When monitoring selects both RICs, `one_agent_per_record` gives the record to
   Non-RT. A holding Non-RT then means no action at all. The heuristic arm is
   partly measuring the monitoring agent's routing, not the heuristic's rules.
2. **The reviewer rejects correct tools that the objective did not name.** The
   monitoring objective prescribes a mechanism ("increase PRB"), and the reviewer
   enforces it as goal alignment. This is a governance false rejection the current
   metrics cannot see.
3. **Cost.** The LLM used 4.5× the input tokens and 3× the per-record latency for
   a slightly worse outcome.

**Verdict (3f).** Near tie on outcome: neither mitigated the fault, and both
recovered only when it self-cleared. The heuristic edges it (92 vs 107 violation
records, no "worse" actions, ~¼ of the tokens). This is not a test of the
heuristic's rules: its Near-RT never ran.

---

## 4. Verdict

**The LLM is the better decision-maker; the heuristic is safer only by being
inert.** Across both scenarios the LLM wins on routing, governance-trust,
efficiency (≈1.3 proposals per action vs the heuristic's 1.0–4.4), thrashing, and
is the only arm that recovers faults **by its own action**. But in both scenarios
its mean KPI gain is **negative**, driven by a recurring misuse of
`adjust_link_adaptation` and `optimize_scheduler` — Near-RT tools that trade away
the very throughput that is violated — especially on faults that are not
PRB-limited or are self-clearing.

So the defensible claim is **not** "LLM beats heuristic" universally. It is:

> The LLM agentic controller makes substantially better **decisions** (routing,
> tool selection trust, efficiency, decisiveness) than the rule-based baseline,
> but currently takes **riskier actions**: on non-PRB-limited / interference
> faults it acts into tools that reduce throughput, where the inert heuristic
> avoids harm by doing little. Neither controller truly mitigates self-clearing
> radio interference.

The severe demand surge (3c) adds a third point: **when nothing can help, the
LLM does not hold.** It keeps acting, and a control change it leaves in place
(the scheduler) can outlast the fault and extend the violation. The heuristic's
apparent restraint is mostly governance rejecting its proposals.

The link degradation (3d) is the first matched comparison against the general
heuristic (D6), where both controllers can solve the fault, and the heuristic
wins outright. The LLM found the right fix, but its first action (a PRB guarantee
for URLLC, after being routed to Non-RT) starved eMBB, and it never traced that
damage back to its own change. Across 3c and 3d the same failure recurs: **the
LLM does not undo its own changes**, so their side effects outlast both the fault
and the fix. The earlier claim that the LLM makes better *decisions* is weakened:
it held in 3a–3c against a PRB-only heuristic that could not solve radio faults.
It must be re-checked against the general heuristic (O7).

The first interference LLM run (3a′) shows the spread. On the same scenario, one
LLM run was the best controller measured (0 harmful choices, KPI gain +0.19, no
damage after the fault) and another the worst (180 post-fault violation steps).
The difference is whether the LLM left a harmful change in place. LLM results
therefore need repeats (O2) and a post-fault metric (O6) before they support any
claim. Routing accuracy is not a proxy for outcome: the best run scored 0.20.

3e and 3f add two points. On a demand surge that QoS priority can fix (3e), the
LLM wins clearly: 10 vs 54 violation records, and no lasting damage. On a
single-slice interference fault that only +6 dB power fixes (3f), neither
controller mitigates it. Both results are shaped by the system around the
controllers more than by the controllers: monitoring routing plus
`one_agent_per_record` kept the heuristic's Near-RT from acting (3e, 3f), and
the governance reviewer rejected the LLM's power proposals because the objective
named PRB (3f). Until O9 and O10 are fixed, scenario verdicts partly measure
monitoring and governance, not the RIC controller that is swapped.

---

## 5. Open items

- **O1 — Fix the action-safety gap.** Extend the hold guidance to the
  radio-interference / `unclear`-diagnosis case, and discourage
  `adjust_link_adaptation` / `optimize_scheduler` when the violated KPI is
  throughput under interference. Expected to cut the 32 harmful choices and pull
  KPI gain toward 0 without losing the routing/efficiency wins.
- **O2 — Repeats.** gpt-oss is non-deterministic at temp 0. The −0.57 KPI gain
  and 50 "worse" outcomes need 2–3 repeats per scenario before they go in the
  paper; embb_prb_starvation needs larger samples than n=2/10. 3a′ makes this
  concrete: two LLM runs of the same scenario gave KPI gain +0.19 and −0.57.
- **O3 — Remaining campaign scenarios** (LLM + heuristic pairs):
  embb_prb_starvation_bs4, two_cell_embb_starvation, embb_prb_starvation_pf,
  cell_outage (self-recovers; restraint case like 3c). embb_demand_surge (3e)
  and cell_interference (3f) are done. baseline_bs2 (no fault) is done: both arms 0 violations,
  0 actions (sanity check passed, not tabulated).
- **O5 — Hold rule across agents.** Make "stop after two non-improving actions"
  count every executed action on the slice, not just the agent's own, and add:
  undo a control change that did not help once the cause clears (3c). Also:
  when another slice on the cell starts violating right after one of your
  actions, consider reverting that action first (3d).
- **O7 — Re-run the heuristic arms of 3a–3c** with the general heuristic (D6),
  so every scenario compares against the same baseline.
- **O8 — Non-RT hold on radio faults.** When CQI has dropped while PRB is not
  the bottleneck, a PRB policy cannot help: hold (the heuristic already does).
  3d's harm started with a Non-RT PRB guarantee on a radio fault.
- **O9 — Let Near-RT act when the escalated Non-RT holds.** With
  `one_agent_per_record`, a record that monitoring routes to both RICs goes to
  Non-RT only. If Non-RT holds, nothing acts. This cost the heuristic 52 steps in
  3e and the whole fault in 3f. Option: when the escalated agent returns
  `no_action`, give the record to the next selected agent. This keeps one
  *acting* agent per record, so attribution survives. It changes both arms, so it
  is a design decision, not a fix to one arm.
- **O10 — Governance: an objective's mechanism is not the goal.** The reviewer
  rejected power +2 dB in 3f as "does not match the objective (increase PRB)".
  Either the monitoring objective should state the KPI target only, not a tool,
  or the reviewer prompt should judge goal alignment by the KPI. Also count such
  rejections in the metrics: a rejected proposal in the fix's direction, even
  below the oracle threshold.
- **O6 — Post-fault metric.** Add violation steps after the fault window ends
  (and the control state left behind) to `scripts/metrics/outcomes.py`, so
  lasting harm shows up even when the oracle's `harmful` list is empty.
- **O4 — Reproducibility harness** (`compare_controllers.py`) to regenerate these
  tables from `scenario_runs/*/metrics.json` on demand.
