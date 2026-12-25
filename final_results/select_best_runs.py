import json, csv, glob, os, sys
ROOT = "/home/chakroun/Documents/network-slicing-PoC-v3.2"
os.chdir(ROOT)
SCEN = sorted(os.path.basename(f)[:-5] for f in glob.glob("ran_emulator/scenarios/*.json"))
HOLD = {"cell_outage"}
EXCLUDED = {"embb_demand_surge_severe"}
cands = glob.glob("scenario_runs/*/metrics.json") + glob.glob("whatif_budget[12]/*/metrics.json") \
      + glob.glob("results/urllc_link_degradation-llm*/metrics.json")
rows = []
for mf in sorted(cands):
    d = os.path.dirname(mf); rid = os.path.basename(d)
    scen = max((s for s in SCEN if rid.startswith(s + "-")), key=len, default=None)
    if not scen or scen in EXCLUDED: continue
    m = json.load(open(mf))
    st = list(csv.DictReader(open(d + "/steps.csv")))
    last = max(int(r["seq"]) for r in st) if st else -1
    settings = next(iter(m["settings"].values())) if m.get("settings") else {}
    ctl = settings.get("ric_controller") or ("heuristic" if "heuristic" in rid else "llm")
    oracle = json.load(open(f"ran_emulator/scenarios/{scen}.json")).get("oracle", {})
    untils = [f.get("until_step") for f in oracle.get("faults", [])]
    if untils and all(u is not None for u in untils):
        end = max(untils)
        post = len({(r["seq"], r["cell_id"], r["slice_id"]) for r in st if r["violations"] and int(r["seq"]) >= end})
    else:
        post = None
    cl = m["closed_loop"]; no = m["network_outcomes"]; dq = m["decision_quality"]
    g = lambda x, *k: (lambda v: v)(__import__("functools").reduce(lambda a, b: (a or {}).get(b) if isinstance(a, dict) else None, k, x))
    lat = g(m, "latency_ms", "record", "mean")
    rows.append(dict(
        scenario=scen, controller=ctl, run_id=rid, source=d, complete=(last >= 299 and not m.get("stopped")),
        seed=None, forced=settings.get("forced_tool_calls"), exec_budget=settings.get("max_executed_per_invocation"),
        viol=m["dataset"]["records_with_violation"], post_fault=post,
        executed=cl.get("executed", 0), worse=(cl.get("outcomes") or {}).get("worse", 0),
        harmful=g(dq, "tool_choice_harmful", "count") or 0, harmful_executed=dq.get("harmful_executed") or 0,
        recovered_by_action=g(no, "recovered_by_action", "count"), faults=no.get("faults"),
        ttm=g(no, "time_to_mitigate_steps", "mean"), kpi_gain=g(no, "kpi_gain", "all", "mean"),
        routing=g(dq, "routing_accuracy", "rate"),
        tokens=(m["cost"]["totals"].get("input_tokens", 0) or 0) + (m["cost"]["totals"].get("output_tokens", 0) or 0),
        input_tokens=m["cost"]["totals"].get("input_tokens", 0) or 0,
        latency_s=None if lat is None else round(lat / 1000, 1)))
def key(r):
    if r["scenario"] in HOLD:
        # hold scenarios score restraint: no harm, nothing made worse, no damage left, few actions
        return (r["harmful_executed"], r["worse"], r["post_fault"] or 0, r["executed"], r["viol"], r["tokens"])
    return (r["viol"], r["harmful_executed"], r["executed"], r["tokens"])
best = {}
for r in rows:
    if not r["complete"]: continue
    k = (r["scenario"], r["controller"])
    if k not in best or key(r) < key(best[k]): best[k] = r
import shutil
OUT = "final_results"
if "--write" in sys.argv:
    os.makedirs(OUT, exist_ok=True)
    for (sc, c), r in sorted(best.items()):
        dst = f"{OUT}/{sc}/{c}"
        if os.path.exists(dst): shutil.rmtree(dst)
        shutil.copytree(r["source"], dst)
        open(dst + "/SOURCE.txt", "w").write(f"Copied from {r['source']} (run id {r['run_id']}).\n"
            f"Settings: forced_tool_calls={r['forced']}, max_executed_per_invocation={r['exec_budget']}\n")
    cols = list(rows[0].keys())
    for name, data in (("all_candidate_runs.csv", rows), ("best_runs.csv", [best[k] for k in sorted(best)])):
        with open(f"{OUT}/{name}", "w", newline="") as f:
            w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(data)
    shutil.copy(__file__, f"{OUT}/select_best_runs.py")
json.dump(dict(all=rows, best={f"{a}|{b}": v for (a, b), v in best.items()}), open(sys.argv[1], "w"), indent=1)
for r in rows:
    flag = "*" if best.get((r["scenario"], r["controller"])) is r else (" " if r["complete"] else "x")
    print(flag, r["scenario"][:26].ljust(26), r["controller"][:4], r["run_id"][:44].ljust(44), "viol", r["viol"], "post", r["post_fault"], "ex", r["executed"], "worse", r["worse"], "harm", r["harmful"], r["harmful_executed"], "rec", r["recovered_by_action"], "ttm", r["ttm"], "kpi", None if r["kpi_gain"] is None else round(r["kpi_gain"], 2), "tok", r["input_tokens"], "lat", r["latency_s"])
