"""Run experiments: every scenario x variant x seed x repeat of YAML specs.

    poetry run python scripts/run_experiment.py experiments/governance_ablation.yaml --dry-run
    poetry run python scripts/run_experiment.py --campaign paper-v1 \\
        experiments/governance_ablation.yaml experiments/agent_ablation.yaml

A spec (experiments/*.yaml):

    name: governance_ablation
    scenarios: [embb_prb_starvation, cell_interference]
    seeds: [1, 2, 3]
    repeats: 1                 # identical reruns of each cell (reproducibility)
    steps: 60                  # must reach every scenario's fault (checked)
    base: {temperature: 0}     # settings every variant starts from
    variants:                  # name -> settings overrides (src/core/settings.py)
      full: {}
      no_review: {governance_llm_review: false}

Each run is an ordinary closed-loop run (scripts/run_loop.py) under its
variant's settings, with the id [<campaign>/]<name>/<variant>/<scenario>/s<seed>/r<k>.

Results layout. Without --campaign an experiment writes results/<name>/. With
--campaign, every experiment of the campaign goes under one folder, listed in
its campaign.json, and the campaign is compared as a whole:

    results/<campaign>/
        campaign.json                     experiments, specs, git commit, dates
        <experiment>/manifest.json        runs and their status
        <experiment>/comparison.csv ...   variants of that experiment
        summary/                          every experiment/variant side by side

A run already finished in MongoDB is skipped, so an interrupted campaign
resumes where it stopped: rerun the same command. A run stopped by the model
provider (every model rate-limited) is rerun on resume; until then it is left
out of the comparisons.

Start the stack first (scripts/start_stack.sh).
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import logging
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ran_emulator.scenarios import load_scenario
from scripts import run_loop
from src.core.settings import RunSettings
from src.observability.logging import configure_logging
from src.repositories.mongo_repository import MongoRepository

logger = logging.getLogger("run_experiment")

NAME = r"^[A-Za-z0-9_.-]+$"


class ExperimentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=NAME)
    description: str = ""
    scenarios: list[str] = Field(min_length=1)
    seeds: list[int | None] = Field(default_factory=lambda: [None])
    repeats: int = Field(default=1, ge=1)
    steps: int = Field(default=run_loop.DEFAULT_STEPS, ge=1)
    emulator_url: str = run_loop.DEFAULT_EMULATOR_URL
    base: dict[str, Any] = Field(default_factory=dict)
    variants: dict[str, dict[str, Any]] = Field(default_factory=lambda: {"default": {}})

    @field_validator("variants")
    @classmethod
    def _valid_variants(cls, variants: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if not variants:
            raise ValueError("at least one variant")
        return variants

    def settings(self, variant: str) -> RunSettings:
        return RunSettings(**{**self.base, **self.variants[variant]})

    def cells(self, campaign: str | None = None) -> list[dict[str, Any]]:
        """The runs of the experiment, in execution order."""
        prefix = f"{campaign}/" if campaign else ""
        out = []
        for variant, scenario, seed, repeat in itertools.product(
                self.variants, self.scenarios, self.seeds, range(self.repeats)):
            seed_label = "default" if seed is None else seed
            out.append({"run_id": f"{prefix}{self.name}/{variant}/{Path(scenario).stem}"
                                  f"/s{seed_label}/r{repeat}",
                        "variant": variant, "scenario": scenario, "seed": seed,
                        "repeat": repeat})
        return out

    def unreachable_faults(self) -> list[str]:
        """Scenario faults that start at or after the last step of a run."""
        problems = []
        for scenario in self.scenarios:
            oracle = load_scenario(scenario).oracle
            for fault in oracle.faults if oracle else []:
                if fault.from_step >= self.steps:
                    problems.append(f"{Path(scenario).stem}: the {fault.slice} fault starts at "
                                    f"step {fault.from_step}, the runs stop after "
                                    f"{self.steps} steps")
        return problems


def load_spec(path: Path) -> ExperimentSpec:
    spec = ExperimentSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    for variant in spec.variants:      # fail before running anything
        spec.settings(variant)
    problems = spec.unreachable_faults()
    if problems:
        raise ValueError(f"{path}: raise `steps`, a run would never see the fault: "
                         + "; ".join(problems))
    return spec


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def experiment_dir(results_dir: Path, spec: ExperimentSpec, campaign: str | None) -> Path:
    return results_dir / campaign / spec.name if campaign else results_dir / spec.name


def register(campaign_dir: Path, spec: ExperimentSpec, spec_path: Path | None,
             manifest_path: Path) -> None:
    """Add (or refresh) an experiment in the campaign index."""
    index_path = campaign_dir / "campaign.json"
    index = (json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists()
             else {"campaign": campaign_dir.name,
                   "created_at": datetime.now(UTC).isoformat(), "experiments": []})
    entry = {"name": spec.name, "spec": str(spec_path) if spec_path else None,
             "manifest": str(manifest_path.relative_to(campaign_dir)),
             "runs": len(spec.cells()), "git_commit": run_loop._git_commit(),
             "updated_at": datetime.now(UTC).isoformat()}
    index["experiments"] = [e for e in index["experiments"] if e["name"] != spec.name] + [entry]
    _write(index_path, index)


async def run_experiment(spec: ExperimentSpec, *, results_dir: Path = Path("results"),
                         campaign: str | None = None, spec_path: Path | None = None,
                         force: bool = False, per_run_results: bool = False,
                         emulator=None, mcp_clients=None,
                         repository: MongoRepository | None = None) -> Path:
    """Run (or resume) every cell; return the manifest path.
    `emulator`/`mcp_clients` are for tests (in-process stack)."""
    repository = repository or MongoRepository()
    out_dir = experiment_dir(results_dir, spec, campaign)
    manifest_path = out_dir / "manifest.json"
    manifest = {"experiment": spec.model_dump(mode="json"), "campaign": campaign,
                "spec": str(spec_path) if spec_path else None,
                "runs": spec.cells(campaign), "started_at": datetime.now(UTC).isoformat()}
    _write(manifest_path, manifest)
    if campaign:
        register(results_dir / campaign, spec, spec_path, manifest_path)

    for position, cell in enumerate(manifest["runs"]):
        done = repository.runs.find_one({"_id": cell["run_id"]}, {"status": 1, "summary": 1})
        if done and is_complete(done, spec) and not force:
            cell["status"] = "finished (resumed)"
            logger.info("Skip %s: already finished", cell["run_id"])
            continue
        if done:
            # Forced, or left stopped, interrupted or short by an earlier
            # attempt: start over.
            repository.delete_run(cell["run_id"])
        cell["started_at"] = datetime.now(UTC).isoformat()
        logger.info("Run %s", cell["run_id"])
        try:
            await run_loop.run_loop(
                run_loop.RunConfig(
                    run_id=cell["run_id"], scenario=cell["scenario"], steps=spec.steps,
                    seed=cell["seed"], emulator_url=spec.emulator_url,
                    results_dir=out_dir / "runs" if per_run_results else None,
                    settings=spec.settings(cell["variant"]), experiment=spec.name,
                    variant=cell["variant"], repeat=cell["repeat"]),
                emulator=emulator, mcp_clients=mcp_clients)
            run = repository.runs.find_one({"_id": cell["run_id"]},
                                           {"status": 1, "stop_reason": 1}) or {}
            cell["status"] = run.get("status", "unknown")
            if run.get("stop_reason"):
                cell["stop_reason"] = run["stop_reason"]
        except Exception as exc:
            logger.exception("Run %s failed", cell["run_id"])
            cell["status"], cell["error"] = "error", f"{type(exc).__name__}: {exc}"
        cell["finished_at"] = datetime.now(UTC).isoformat()
        _write(manifest_path, manifest)
        if cell["status"] == "stopped":
            # Every model of the fallback chain is rate-limited: the next runs
            # would stop at their first record too. Halt; resume later.
            manifest["halted"] = cell.get("stop_reason") or "model provider stopped"
            logger.error("%s: the model provider is rate-limited; halting after %s (%d runs "
                         "not started). Rerun the same command later to resume.",
                         spec.name, cell["run_id"], len(manifest["runs"]) - position - 1)
            break

    manifest["finished_at"] = datetime.now(UTC).isoformat()
    _write(manifest_path, manifest)
    if campaign:
        register(results_dir / campaign, spec, spec_path, manifest_path)
    statuses = [c.get("status", "not started") for c in manifest["runs"]]
    incomplete = [s for s in statuses if s not in ("finished", "finished (resumed)")]
    if incomplete:
        logger.warning("%s: %d of %d runs did not finish (%s); rerun the same command to "
                       "resume them", spec.name, len(incomplete), len(statuses),
                       ", ".join(sorted(set(incomplete))))
    return manifest_path


def is_complete(run: dict[str, Any], spec: ExperimentSpec) -> bool:
    """A finished run that went through every step of the spec (a run cut
    short and closed by older code could be marked finished)."""
    return (run.get("status") == "finished"
            and (run.get("summary") or {}).get("steps") == spec.steps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("specs", type=Path, nargs="+", help="Experiment YAML file(s).")
    parser.add_argument("--campaign", default=None,
                        help="Group the experiments under results/<campaign>/ and compare "
                             "them together at the end.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--dry-run", action="store_true", help="Print the runs and stop.")
    parser.add_argument("--force", action="store_true",
                        help="Rerun runs already finished (their stored results are replaced).")
    parser.add_argument("--per-run-results", action="store_true",
                        help="Also write <experiment>/runs/<run_id>/ for every run.")
    parser.add_argument("--no-compare", action="store_true",
                        help="Do not compare at the end.")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-json", action="store_true", help="Also log JSON lines to logs/.")
    args = parser.parse_args()
    if args.campaign is not None and not re.match(NAME, args.campaign):
        parser.error(f"--campaign must match {NAME}")

    specs = [(path, load_spec(path)) for path in args.specs]   # all valid before any run
    names = [spec.name for _, spec in specs]
    if len(set(names)) != len(names):
        parser.error(f"experiment names must be unique: {names}")
    configure_logging("run_experiment", args.log_level, json_file=args.log_json)

    if args.dry_run:
        total = 0
        for path, spec in specs:
            cells = spec.cells(args.campaign)
            total += len(cells) * spec.steps
            print(f"\n{path} -> {experiment_dir(args.results_dir, spec, args.campaign)}/")
            for cell in cells:
                print(f"  {cell['run_id']:72s} "
                      f"{spec.variants[cell['variant']] or 'base settings'}")
            print(f"  {len(cells)} runs x {spec.steps} steps")
        print(f"\nTotal: {sum(len(s.cells()) for _, s in specs)} runs, {total} emulator steps")
        return

    manifests = []
    halted = None
    for path, spec in specs:
        manifest = asyncio.run(run_experiment(
            spec, results_dir=args.results_dir, campaign=args.campaign, spec_path=path,
            force=args.force, per_run_results=args.per_run_results))
        manifests.append(manifest)
        print(f"manifest: {manifest}")
        halted = json.loads(manifest.read_text(encoding="utf-8")).get("halted")
        if halted:
            print(f"\nHalted: {halted}\nThe later runs and experiments were not started. "
                  "Rerun the same command once the provider's limit resets: finished runs "
                  "are skipped.")
            break
    if not args.no_compare:
        _compare(manifests, args)
    if halted:
        sys.exit(3)


def _compare(manifests: list[Path], args: argparse.Namespace) -> None:
    """Compare what finished so far (a halted experiment can have none yet)."""
    from scripts.compare_experiment import compare, compare_campaign

    for manifest in manifests:
        try:
            print(f"comparison: {compare(manifest)}")
        except ValueError as exc:
            print(f"no comparison: {exc}")
    if args.campaign:
        try:
            print(f"campaign summary: {compare_campaign(args.results_dir / args.campaign)}")
        except ValueError as exc:
            print(f"no campaign summary: {exc}")


if __name__ == "__main__":
    main()
