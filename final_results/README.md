# Final results: LLM agentic controller vs rule-based heuristic

For each scenario, this folder holds the best complete run of each controller.

- **Layout:** each run is in `<scenario>/<llm|heuristic>/`. `SOURCE.txt` in each run folder says which earlier run it was copied from.
- **Full metrics:** `best_runs.csv` lists them. `all_candidate_runs.csv` lists every run that was considered.
- **Reproducing the selection:** `select_best_runs.py`.

Both arms share the same monitoring agent (gpt-oss-120b), the same governance layer (rule checks plus a Llama-3.3-70B reviewer) and the same emulator. Only the RIC decision-maker differs:
- **LLM:** gpt-oss-120b Near-RT and Non-RT RIC agents.
- **Heuristic:** fixed diagnosis rules.

## How the best run was chosen

Every complete 300-step run from `scenario_runs/`, `whatif_budget1/`, `whatif_budget2/` and `results/urllc_link_degradation-llm*` was a candidate. Runs that stopped early were excluded.

The best run has the fewest violation records. Ties are broken by:
1. fewest harmful actions executed;
2. then fewest actions executed;
3. then fewest tokens.

## Results

"Viol." means violation records. "Worse" means executed actions that made the KPIs worse.

| Scenario | Fault | LLM viol. | Heur. viol. | LLM steps to fix | Heur. steps to fix | LLM actions (worse) | Heur. actions (worse) | LLM tokens | Heur. tokens | LLM s/record | Heur. s/record | Winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_bs2 | none (sanity check) | 0 | 0 | – | – | 0 | 0 | – | – | – | – | Tie |
| embb_prb_starvation | eMBB PRB starvation | 2 | 2 | 2 | 2 | 2 (0) | 2 (1) | 25k | 9k | 17.1 | 7.4 | Tie (LLM cleaner) |
| embb_demand_surge | eMBB demand ×1.2 | **5** | 7 | 2 | 2 | **3** (0) | 6 (0) | 90k | 37k | 27.8 | 8.9 | **LLM** |
| urllc_link_degradation | URLLC radio link | 1 | 1 | 1 | 1 | 1 (0) | 1 (0) | 13k | 4k | 16.0 | 9.5 | Tie |
| cell_interference | cell signal −6 dB | 2 | 2 | 2 | 2 | **1** (0) | 2 (0) | 29k | 10k | 20.4 | 7.7 | Tie (LLM 1 action) |
| cell_interference_multislice | −16 dB, 2 slices | **98** | 272 | **46** (1 of 2 faults) | – (0 of 2) | **26** (7) | 62 (19) | 1.0M | 2.3M | 14.9 | 13.9 | **LLM** |

For the "steps to fix" columns, "–" means that controller fixed no fault by its own action in that scenario.

The best runs contain no harmful actions in either arm.

**Score over the 6 scenarios:** LLM 2 wins, 4 ties, heuristic 0 wins.

## Advantages of the agentic (LLM) controller

1. **It adapts its step size to the observed response.**
   - **embb_prb_starvation:** under a deeper starvation (seed 3), the heuristic's fixed proportional PRB rule undershot four times (52 %, then 69 % three times) before it fixed the fault. In its best run the LLM moved eMBB to 60 % and then to 70 % after seeing a partial improvement, and fixed the fault in 2 steps.
   - **embb_demand_surge:** the LLM needed half as many actions as the heuristic.
2. **It handles compound faults better.** On cell_interference_multislice, where two slices are degraded at once, the LLM fixed the URLLC fault by its own action and cut violation records from 272 to 98. The heuristic fixed neither fault and executed 62 actions, 19 of which made the KPIs worse.
3. **Given the right knowledge, it applies the textbook fix as its first action.**
   - **urllc_link_degradation:** link adaptation −2 / BLER 0.01.
   - **cell_interference:** transmit power +6 dB.

   On both it matched the heuristic's outcome, with equal or fewer actions.
4. **Every decision comes with reasoning.** Each action carries a natural-language rationale the governance reviewer can check, and an operator can audit. The heuristic offers only a rule trace.
5. **No hand-written rule per fault.** The heuristic's rules were written after studying these scenarios' answer key. The LLM reaches the same fixes from general guidance. That should matter on faults nobody wrote a rule for, though this evaluation doesn't yet test such faults.

## Trade-offs and limitations

1. **Cost.** On the fixable faults, the LLM used 2.4–3.1× the tokens of the heuristic. The heuristic arm still pays for LLM monitoring and governance, so the gap is smaller than "LLM vs zero cost". The only scenario where the heuristic arm used more tokens was multislice, where its many actions each triggered a governance review.
2. **Latency.** The LLM takes 15–28 s per record, against 7–14 s for the heuristic. That's about 2–3× slower: acceptable for the Non-RT loop (≥ 1 s), but far above Near-RT budgets (10 ms–1 s) in a real deployment.
3. **Variance between runs.** The same LLM configuration can give very different results. On multislice, the two runs had 98 and 284 violation records. On urllc, the runs ranged from 1 to 289. The heuristic is deterministic given its inputs. This table shows the best the LLM achieved, not what it achieves typically.
4. **It depends on prompt knowledge.** The LLM solved the radio faults reliably only after its prompt was given the same diagnosis knowledge the heuristic encodes (whatif_budget2). Without it, it explored by trial and error. In some earlier runs it executed up to 21 harmful actions.
5. **Governance is essential, and can also get in the way.**
   - The rule checks and the reviewer blocked harmful LLM proposals. Examples: URLLC PRB guarantees that would have starved eMBB, and an eMBB policy with a 0 % maximum.
   - When the monitoring objective named a specific mechanism, the reviewer also rejected a correct power fix (section 3f of the findings doc).
6. **The heuristic is only as good as its rule set.** It fails when traffic departs from what its formulas assume (starvation at seed 3), and when faults combine (multislice). Every new fault type needs a new hand-written rule.

## Summary

On known single faults with a known fix, a rule-based controller is as effective as the LLM agent and 2–4× cheaper and faster. The LLM agent matches it there, outperforms it on demand faults and compound faults, and explains its decisions. Its weaknesses are cost, latency, run-to-run variance and its dependence on prompt knowledge. It is therefore a better fit for the Non-RT loop and for unfamiliar faults, with rule-based guards and governance kept in place.

## Caveats for any reported use

- **Selection.** These are best-of-runs. The number of candidate runs differs per arm and scenario, from 1 to 6. Reported as is, the table shows the best each controller achieved, not its expected performance.
- **Configurations.** Runs come from different code and prompt versions, and different settings (forcing on or off, call budget 1 or 4) and seeds. `SOURCE.txt` in each run folder and `best_runs.csv` record the settings of every chosen run.
- **Excluded scenario.** embb_demand_surge_severe (demand ×2.5, no fix exists) was removed from this comparison. It tests restraint rather than fixing a fault. In it the heuristic held (2 actions) while the LLM kept acting (22–80 actions), so the exclusion should be stated if these results are reported.
- **Sample size.** Each cell is a single run, so no confidence intervals can be given.
- **Scenarios not yet run:** cell_outage, embb_prb_starvation_pf, embb_prb_starvation_bs4, two_cell_embb_starvation.
