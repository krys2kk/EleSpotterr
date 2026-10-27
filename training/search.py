"""
Hyper-parameter search on the validation split, one group of parameters at a time.

    python training/search.py            # all stages, results appended to training/runs/search.jsonl
    python training/search.py --final    # re-train the best configs with 3 seeds, write training/runs/best.json
    python training/search.py --stability [config.json] --seeds 5   # one config, several seeds
    python training/search.py --seed-grid [config.json] --seeds 3   # init seed x augmentation seed

Stage "model" varies the network and the optimiser on one profile bank; stage "profile" varies
sharpening and sampling; stage "aug" varies augmentation strength. Each stage starts from the best
configuration so far. Validation has 127 resistors, so differences below ~2 points are noise; the
final choice averages 3 seeds.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.profiles import labelled_items  # noqa: E402
from training.train import RunConfig, fit, split_items  # noqa: E402

RUNS = ROOT / "training" / "runs"
LOG = RUNS / "search.jsonl"
BEST = RUNS / "best.json"

# Kernel 3 was dropped after a first round: those networks merged adjacent bands (about half of the
# validation errors were missing bands, loss stuck near 0.7), kernel 5 did not, on two seeds.
MODEL_GRID = {
    "channels": [32, 48, 64], "blocks": [2, 3, 4], "kernel": [5, 7], "gru": [0, 32], "dropout": [0.1, 0.2, 0.3],
}
TRAIN_GRID = {"lr": [2e-3, 4e-3, 6e-3], "epochs": [150, 250]}
PROFILE_GRID = [
    {"sharpen_amount": 0.0}, {"sharpen_amount": 0.5}, {"sharpen_amount": 1.5},
    {"sharpen_sigma": 2.0}, {"ribbon": 0.06}, {"ribbon": 0.15}, {"extend": 0.05}, {"extend": 0.18}, {"length": 96},
]
AUG_GRID = [
    {"small": 0.2}, {"small": 0.6}, {"endpoint_jitter": 0.05}, {"endpoint_jitter": 0.16},
    {"gain": 0.06}, {"gain": 0.2}, {"normal_jitter": 0.1}, {"blur_sigma": 0.0},
]


def _logged() -> list[dict]:
    return [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []


def _run(config: RunConfig, stage: str, train_items, val_items) -> dict:
    done = [r for r in _logged() if RunConfig.from_dict(r["config"]).to_dict() == config.to_dict()]
    if done:
        return done[0]
    t0 = time.time()
    _, metrics, _ = fit(config, train_items, val_items, verbose=False)
    record = {"stage": stage, "config": config.to_dict(), "val": metrics, "seconds": round(time.time() - t0)}
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"[{stage}] value {metrics['value']:.1%} seq {metrics['sequence']:.1%} (epoch {metrics['epoch']}, "
          f"{record['seconds']} s)  {_diff(config)}", flush=True)
    return record


def _diff(config: RunConfig) -> str:
    base, d = RunConfig().to_dict(), config.to_dict()
    return ", ".join(f"{g}.{k}={v}" for g in d for k, v in d[g].items() if base[g][k] != v) or "defaults"


def _best(records: list[dict]) -> RunConfig:
    top = max(records, key=lambda r: (r["val"]["value"], r["val"]["sequence"]))
    return RunConfig.from_dict(top["config"])


def _archive_split():
    """The search runs on archive only, so every logged run is comparable; emulator photos join the
    final training (train.py) and are evaluated separately."""
    return split_items(labelled_items(), use_emulator=False)


def search(n_model: int = 14) -> None:
    train_items, val_items = _archive_split()
    print(f"train {len(train_items)}, val {len(val_items)}")
    _run(RunConfig(), "base", train_items, val_items)

    rng = random.Random(0)
    combos = list(itertools.product(*MODEL_GRID.values(), *TRAIN_GRID.values()))
    for combo in rng.sample(combos, n_model):
        m = dict(zip(MODEL_GRID, combo[:len(MODEL_GRID)]))
        t = dict(zip(TRAIN_GRID, combo[len(MODEL_GRID):]))
        base = RunConfig()
        config = replace(base, model=replace(base.model, **m), train=replace(base.train, **t))
        _run(config, "model", train_items, val_items)

    best = _best(_logged())
    for change in PROFILE_GRID:
        _run(replace(best, profile=replace(best.profile, **change)), "profile", train_items, val_items)
    best = _best(_logged())
    for change in AUG_GRID:
        _run(replace(best, aug=replace(best.aug, **change)), "aug", train_items, val_items)
    print("best so far:", _diff(_best(_logged())))


def final(top: int = 4, seeds: int = 3) -> None:
    """
    Re-train the best `top` distinct networks (model + optimiser settings; variants that differ only
    in profile or augmentation count as one, represented by their best run) with `seeds` seeds and
    keep the best mean. Some configurations converge on one seed and stay on the all-blank CTC
    plateau on another, so the mean matters more than the single best run.
    """
    train_items, val_items = _archive_split()
    best_per_network: dict[str, dict] = {}
    for r in _logged():
        if r["stage"] == "final":
            continue
        network = json.dumps({"model": r["config"]["model"], "train": {**r["config"]["train"], "seed": 0}}, sort_keys=True)
        if network not in best_per_network or (r["val"]["value"], r["val"]["sequence"]) > (
                best_per_network[network]["val"]["value"], best_per_network[network]["val"]["sequence"]):
            best_per_network[network] = r
    ranked = sorted(best_per_network.values(), key=lambda r: (r["val"]["value"], r["val"]["sequence"]), reverse=True)[:top]
    results = []
    for r in ranked:
        config = RunConfig.from_dict(r["config"])
        values = [_run(replace(config, train=replace(config.train, seed=s)), "final", train_items, val_items)["val"]["value"]
                  for s in range(seeds)]
        results.append((float(np.mean(values)), float(np.min(values)), config))
        print(f"mean over {seeds} seeds {np.mean(values):.1%} (min {np.min(values):.1%}, values "
              f"{', '.join(f'{v:.1%}' for v in values)}): {_diff(config)}", flush=True)
    best = max(results, key=lambda t: (t[0], t[1]))[2]
    BEST.write_text(json.dumps(best.to_dict(), indent=1), encoding="utf-8")
    print(f"written {BEST}: {_diff(best)}")


def stability(config: RunConfig, seeds: int) -> list[float]:
    """Train one configuration with several seeds (stage "stability") - does it converge every time?"""
    train_items, val_items = _archive_split()
    values = [_run(replace(config, train=replace(config.train, seed=s)), "stability", train_items, val_items)["val"]["value"]
              for s in range(seeds)]
    print(f"{_diff(config)}: {', '.join(f'{v:.1%}' for v in values)}", flush=True)
    return values


def seed_grid(config: RunConfig, seeds: int) -> None:
    """
    Value accuracy for every pair (weight-init / batch-order seed, augmentation-bank seed), to tell
    whether a failed run is caused by the drawn augmentations (a bad column) or by the optimisation
    (a bad row).
    """
    train_items, val_items = _archive_split()
    rows = []
    for init in range(seeds):
        row = []
        for b in range(seeds):
            c = replace(config, train=replace(config.train, seed=init, bank_seed=None if b == init else b))
            row.append(_run(c, "seed-grid", train_items, val_items)["val"]["value"])
        rows.append(row)
    print("init | bank " + " ".join(f"{b:>7d}" for b in range(seeds)))
    for init, row in enumerate(rows):
        print(f"{init:11d} " + " ".join(f"{v:7.1%}" for v in row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--stability", nargs="?", const="", default=None, metavar="CONFIG_JSON",
                        help="train one config (default: RunConfig defaults) with --seeds seeds")
    parser.add_argument("--seed-grid", nargs="?", const="", default=None, metavar="CONFIG_JSON")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    if args.seed_grid is not None:
        cfg = RunConfig.from_dict(json.loads(Path(args.seed_grid).read_text(encoding="utf-8"))) if args.seed_grid else RunConfig()
        seed_grid(cfg, args.seeds)
    elif args.stability is not None:
        cfg = RunConfig.from_dict(json.loads(Path(args.stability).read_text(encoding="utf-8"))) if args.stability else RunConfig()
        stability(cfg, args.seeds)
    elif args.final:
        final()
    else:
        search()
