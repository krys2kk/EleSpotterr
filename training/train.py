"""
Train BandNet on cached profile banks and export it for the backend.

    python training/train.py                  # train the default config, print validation metrics
    python training/train.py --export         # ... and write backend/models/band_net.onnx + band_net.json
    python training/train.py --config training/runs/frames.json --export

Model selection uses only the "val" split (1 archive photo per class); "test" is for
training/evaluate.py, once, at the end. Resistors marked as a bad axis or unclear in the band
position review are used for neither.

With loss = "frames" (the default) the network learns the hand-marked band positions column by
column and the epoch kept is the one whose output agrees best with the marks on validation;
loss = "ctc" is the earlier training from the colour sequence alone.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.bands.band_net import MODEL_DIR, greedy_decode  # noqa: E402
from backend.bands.color_code import CLASSES, choose_direction  # noqa: E402
from backend.bands.features import ProfileParams  # noqa: E402
from training.augment import AugParams  # noqa: E402
from training.model import BandNet, ModelParams, ctc_loss_either_direction, frame_loss  # noqa: E402
from training.positions import frame_targets  # noqa: E402
from training.profiles import Item, bank, labelled_items  # noqa: E402


@dataclass(frozen=True)
class TrainParams:
    epochs: int = 150
    batch: int = 64
    lr: float = 4e-3
    weight_decay: float = 1e-4
    variants: int = 32            # augmented profiles per training resistor
    # Emulator photos join in a second, fine-tuning stage. Mixed into the first stage they kept CTC
    # on its all-blank plateau for most of the run (archive validation 86.5 % -> 44-70 %).
    finetune_epochs: int = 60
    finetune_lr: float = 5e-4
    emulator_weight: int = 2      # each labelled emulator resistor is drawn this many times per epoch
    # "frames": per-column cross entropy against the hand-marked band positions (training.model.frame_loss);
    # "ctc": the colour sequence only, as before the positions were marked
    loss: str = "frames"
    direction_loss: str = "mixture"  # "ctc" only: "mixture" or "min", see training.model.ctc_loss_either_direction
    seed: int = 0                 # weight init, dropout, batch order
    bank_seed: int | None = None  # which augmented profiles are drawn; None = same as seed
    # Draw resistors with rare colours more often: weight = mean over its bands of
    # (frequency of the colour) ** -colour_balance. 0 = every resistor once per epoch.
    colour_balance: float = 0.0


@dataclass(frozen=True)
class RunConfig:
    model: ModelParams = field(default_factory=ModelParams)
    profile: ProfileParams = field(default_factory=ProfileParams)
    aug: AugParams = field(default_factory=AugParams)
    train: TrainParams = field(default_factory=TrainParams)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "RunConfig":
        # runs logged before these options existed used CTC with "min", and raw inputs
        train = {"loss": "ctc", "direction_loss": "min", **d["train"]}
        model = {"standardise_inputs": False, "zero_init_head": False, **d["model"]}
        return RunConfig(ModelParams(**model), ProfileParams(**d["profile"]),
                         AugParams(**d["aug"]), TrainParams(**train))


def score(log_probs: np.ndarray, items: list[Item], spans: np.ndarray | None = None) -> dict:
    """
    Value / exact sequence / band count accuracy of decoded network outputs, and, for the
    resistors with marked band positions (spans: (N, MAX_BANDS, 3) in profile columns), how well
    the per-column output agrees with the marks:
      agreement - mean over columns of the probability the network gives to the marked class,
                  sum_k p_k t_k (t: the marked share of each class in the column);
      frame_acc - share of columns whose most likely class is the marked one.
    """
    value = sequence = count = 0
    for lp, it in zip(log_probs, items):
        bands = greedy_decode(lp, CLASSES)
        reading = choose_direction([b.colour for b in bands], centres=[(b.start + b.end) / 2 for b in bands])
        count += len(bands) == len(it.bands)
        if reading is not None:
            value += it.ohms is not None and abs(reading.ohms - it.ohms) <= 1e-6 * max(it.ohms, 1e-9)
            sequence += tuple(reading.bands) == it.bands
    n = max(1, len(items))
    out = {"value": value / n, "sequence": sequence / n, "count": count / n, "n": len(items)}
    if spans is not None:
        marked = spans[:, :, 0].max(axis=1) > 0
        if marked.any():
            targets = frame_targets(spans[marked], log_probs.shape[1], log_probs.shape[2])
            probs = np.exp(log_probs[marked])
            out["agreement"] = float((probs * targets).sum(-1).mean())
            out["frame_acc"] = float((probs.argmax(-1) == targets.argmax(-1)).mean())
            out["n_marked"] = int(marked.sum())
    return out


def predict(model: BandNet, profiles: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(profiles)).numpy()


def split_items(items: list[Item], use_emulator: bool = True,
                sources: tuple[str, ...] = ("archive", "ozcan")) -> tuple[list[Item], list[Item]]:
    """
    Training and validation resistors of the photo sets in `sources` (plus the emulator photos when
    use_emulator); undetected, flagged (bad axis, unclear) and unlabelled ones (ozcan photos not yet
    reviewed) left out.
    """
    usable = [it for it in items if it.detected and not it.flagged and it.bands]
    train = [it for it in usable if (it.split == "train" and it.record.source in sources)
             or (use_emulator and it.split == "emulator")]
    val = [it for it in usable if it.split == "val" and it.record.source in sources]
    return train, val


def colour_weights(items: list[Item], exponent: float) -> np.ndarray:
    """Sampling probability per resistor, higher for resistors with rare band colours."""
    counts: dict[int, int] = {}
    for it in items:
        for c in it.target:
            counts[c] = counts.get(c, 0) + 1
    w = np.array([np.mean([counts[c] ** -exponent for c in it.target]) for it in items])
    return w / w.sum()


def _epoch(model: BandNet, x_train: np.ndarray, spans: np.ndarray, targets: list, draws: np.ndarray, optimiser,
           schedule, rng: np.random.Generator, batch: int, freeze_batchnorm: bool, tp: "TrainParams",
           probabilities: np.ndarray | None = None) -> float:
    model.train()
    if freeze_batchnorm:  # keep the statistics learned on archive; board photos are a different domain
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.eval()
    order = rng.permutation(draws) if probabilities is None else rng.choice(draws, size=len(draws), p=probabilities)
    losses = []
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        variant = rng.integers(0, x_train.shape[1], size=len(idx))
        log_probs = model(torch.from_numpy(x_train[idx, variant]))
        if tp.loss == "frames":
            frames = frame_targets(spans[idx, variant], log_probs.shape[1], log_probs.shape[2])
            loss = frame_loss(log_probs, torch.from_numpy(frames))
        else:
            loss = ctc_loss_either_direction(log_probs, [targets[j] for j in idx], tp.direction_loss)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimiser.step()
        schedule.step()
        losses.append(loss.item())
    return float(np.mean(losses))


STAGE1_CACHE = ROOT / "training" / "runs" / "stage1_cache"


def _stage1_key(config: RunConfig, archive: list[Item], val_items: list[Item]) -> str:
    settings = config.to_dict()
    for name in ("finetune_epochs", "finetune_lr", "emulator_weight"):  # stage 2 only
        settings["train"].pop(name)
    items = [[it.record.key, it.record.crop, it.record.axis, it.spans] for it in archive + val_items]
    return hashlib.sha1(json.dumps({"v": 2, "config": settings, "items": items}, sort_keys=True).encode()).hexdigest()[:16]


def _selection_key(metrics: dict, loss: float, kind: str) -> tuple:
    """Which epoch of stage 1 to keep: agreement with the marks for "frames", the value read for "ctc"."""
    if kind == "frames":
        return metrics.get("agreement", 0.0), metrics["value"], metrics["sequence"]
    return metrics["value"], metrics["sequence"], -loss


def fit(config: RunConfig, train_items: list[Item], val_items: list[Item], verbose: bool = True):
    """
    Stage 1: archive resistors, one-cycle schedule, the epoch with the best validation is kept.
    Stage 2 (if there are emulator resistors): fine-tuning on archive + emulator with a small
    constant-then-cosine learning rate and frozen batch-norm statistics; its last epoch is kept.
    With loss = "frames" only resistors with marked band positions are trained on.
    Returns (model, validation metrics of the returned weights, per-epoch history).
    """
    tp = config.train
    torch.manual_seed(tp.seed)
    rng = np.random.default_rng(tp.seed)
    if tp.loss == "frames":
        unmarked = [it for it in train_items if it.spans is None]
        if unmarked and verbose:
            print(f"  {len(unmarked)} training resistors have no marked bands and are left out", flush=True)
        train_items = [it for it in train_items if it.spans is not None]
    archive = [it for it in train_items if it.split != "emulator"]
    emulator = [it for it in train_items if it.split == "emulator"]
    x_val, s_val = bank(val_items, config.profile, None)
    x_val, s_val = x_val[:, 0], s_val[:, 0]

    def log(stage, epoch, loss, last):
        metrics = score(predict(model, x_val), val_items, s_val)
        metrics.update(stage=stage, epoch=epoch, loss=loss)
        history.append(metrics)
        if verbose and (epoch % 10 == 0 or last):
            marks = (f"agree {metrics['agreement']:.3f} frame {metrics['frame_acc']:.1%}  "
                     if "agreement" in metrics else "")
            print(f"  [{stage}] epoch {epoch:3d} loss {loss:.3f}  val {marks}value {metrics['value']:.1%} "
                  f"seq {metrics['sequence']:.1%} count {metrics['count']:.1%}", flush=True)
        return metrics

    model = BandNet(config.model)
    history: list[dict] = []
    bank_seed = tp.seed if tp.bank_seed is None else tp.bank_seed
    x_train, s_train = bank(archive, config.profile, config.aug, tp.variants, seed=bank_seed)
    if config.model.standardise_inputs:
        model.set_input_scaling(x_train)
    targets = [torch.tensor(it.target, dtype=torch.long) for it in archive]
    draws = np.arange(len(archive))

    # Stage 1 does not depend on the emulator photos, so it is cached: fine-tuning variants and the
    # cross-validation folds reuse it. RNG states are saved too, so stage 2 runs exactly as without it.
    cache = STAGE1_CACHE / f"{_stage1_key(config, archive, val_items)}.pt"
    if cache.exists():
        saved = torch.load(cache, weights_only=False)
        model.load_state_dict(saved["state"])
        final_metrics = saved["metrics"]
        history += saved["history"]
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if verbose:
            print(f"  [archive] loaded from {cache.name}: val value {final_metrics['value']:.1%}", flush=True)
    else:
        optimiser = torch.optim.AdamW(model.parameters(), lr=tp.lr, weight_decay=tp.weight_decay)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimiser, max_lr=tp.lr, total_steps=tp.epochs * int(np.ceil(len(draws) / tp.batch)))
        best, best_key = None, None
        for epoch in range(tp.epochs):
            loss = _epoch(model, x_train, s_train, targets, draws, optimiser, schedule, rng, tp.batch, False, tp,
                          colour_weights(archive, tp.colour_balance) if tp.colour_balance > 0 else None)
            metrics = log("archive", epoch, loss, epoch == tp.epochs - 1)
            key = _selection_key(metrics, loss, tp.loss)
            if best_key is None or key > best_key:
                best_key, best = key, (copy.deepcopy(model.state_dict()), metrics)
        model.load_state_dict(best[0])
        final_metrics = best[1]
        STAGE1_CACHE.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "metrics": final_metrics, "history": list(history),
                    "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, cache)

    if emulator and tp.finetune_epochs > 0:
        x_emulator, s_emulator = bank(emulator, config.profile, config.aug, tp.variants, seed=bank_seed)
        x_train, s_train = np.concatenate([x_train, x_emulator]), np.concatenate([s_train, s_emulator])
        targets += [torch.tensor(it.target, dtype=torch.long) for it in emulator]
        draws = np.concatenate([np.arange(len(archive))] +
                               [np.full(tp.emulator_weight, len(archive) + i) for i in range(len(emulator))])
        optimiser = torch.optim.AdamW(model.parameters(), lr=tp.finetune_lr, weight_decay=tp.weight_decay)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=tp.finetune_epochs * int(np.ceil(len(draws) / tp.batch)))
        for epoch in range(tp.finetune_epochs):
            loss = _epoch(model, x_train, s_train, targets, draws, optimiser, schedule, rng, tp.batch, True, tp)
            final_metrics = log("finetune", epoch, loss, epoch == tp.finetune_epochs - 1)
    return model, final_metrics, history


def export(model: BandNet, config: RunConfig, metrics: dict, thresholds: dict, model_dir: Path = MODEL_DIR) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, config.model.in_channels, config.profile.length)
    torch.onnx.export(model, dummy, str(model_dir / "band_net.onnx"), input_names=["profile"],
                      output_names=["log_probs"], dynamic_axes={"profile": {0: "batch"}, "log_probs": {0: "batch"}},
                      opset_version=17, dynamo=False)
    meta = {"classes": list(CLASSES), "profile": config.profile.to_dict(), "config": config.to_dict(),
            "thresholds": thresholds, "validation": metrics, "trained": date.today().isoformat()}
    (model_dir / "band_net.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, help="JSON with a RunConfig (e.g. from search.py)")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--no-emulator", action="store_true")
    parser.add_argument("--history", type=Path, help="write the per-epoch validation metrics to this JSON file")
    parser.add_argument("--sources", default="archive,ozcan",
                        help="photo sets to train and select the epoch on, comma separated (archive = barrettotte-mikroskop)")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="where --export writes the model")
    args = parser.parse_args()
    config = RunConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8"))) if args.config else RunConfig()
    items = labelled_items()
    sources = tuple(s.strip() for s in args.sources.split(","))
    train_items, val_items = split_items(items, use_emulator=not args.no_emulator, sources=sources)
    print(f"sources {', '.join(sources)}" + ("" if args.no_emulator else " + emulator (stage 2)"))
    flagged = sum(it.detected and it.flagged and it.split != "test" for it in items)
    print(f"train {len(train_items)} resistors, val {len(val_items)} ({flagged} flagged as bad axis / unclear "
          f"left out), loss {config.train.loss}")
    t0 = time.time()
    model, metrics, history = fit(config, train_items, val_items)
    if args.history:
        args.history.write_text(json.dumps(history, indent=1), encoding="utf-8")
    marks = f"agreement {metrics['agreement']:.3f}, frames {metrics['frame_acc']:.1%}, " if "agreement" in metrics else ""
    print(f"best epoch {metrics['epoch']}: val {marks}value {metrics['value']:.1%}, sequence {metrics['sequence']:.1%}, "
          f"count {metrics['count']:.1%} ({time.time() - t0:.0f} s)")
    if args.export:
        from training.calibrate import calibrate

        export(model, config, metrics, thresholds={}, model_dir=args.model_dir)
        print(f"exported to {args.model_dir}, thresholds {calibrate(args.model_dir)}")


if __name__ == "__main__":
    main()
