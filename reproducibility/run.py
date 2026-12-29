"""Train and measure a fixed set of LoRA registries, one cell at a time."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
from importlib import metadata
import os
from pathlib import Path
import platform
import shutil
import sys

sys.dont_write_bytecode = True
if __package__:
    from . import assets
else:
    import assets

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
TASKS = assets.PLAN["tasks"]
SOURCES = ("learn", "textdata", "mark", "extract", "envelope", "detector",
           "forensics", "rivals", "projections", "signedls", "witness", "metrics",
           "angles", "nullcheck", "stress", "power", "mixture_utility", "refine")


def label(c):
    return c["dataset"] + "_" + c["model"]


def select(ids=None, device=None):
    if ids is None:
        ids = list(range(1, len(TASKS) + 1))
    if not ids or len(set(ids)) != len(ids) or any(type(i) is not int or i < 1 or i > len(TASKS) for i in ids):
        raise ValueError("Choose distinct cell numbers from the plan")
    tasks = [dict(TASKS[i - 1]) for i in sorted(ids)]
    if device is not None:
        if device not in ("cuda", "cpu"):
            raise ValueError("Unknown device")
        for c in tasks:
            c["device"] = device
    return tasks


def check_plan():
    ds, models = assets.components(TASKS)
    if {(c["dataset"], c["model"]) for c in TASKS} != {
        (d, m) for d in assets.SPEC["text"] for m in assets.SPEC["models"]
    } or len(TASKS) != len(ds) * len(models):
        raise ValueError("Unexpected dataset/model grid")
    seeds = set()
    for c in TASKS:
        if c.get("exclude") != ("ag_holdout.npz" if c["dataset"] == "agnews" else None):
            raise ValueError("Incorrect excluded rows file")
        if len(c["seeds"]) != 4 or c["eps"] != [.03, .10] or not c["edits"]:
            raise ValueError("Forensic comparisons need both strengths and four seeds with edits")
        seeds.update(c["seeds"])
    if len(seeds) != 4 * len(TASKS):
        raise ValueError("Non-unique seeds would collide when writing measures")


def manifest():
    paths = [SRC / (n + ".py") for n in SOURCES] + [
        HERE / f for f in ("run.py", "assets.py", "config.py")
    ]
    return {p.relative_to(HERE.parent).as_posix(): assets.digest(p) for p in paths}


def environment():
    packages = {}
    for name in ("numpy", "scipy", "torch", "transformers", "huggingface-hub",
                 "tokenizers", "safetensors", "pyarrow"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "os": platform.system(), "versions": packages}


@contextmanager
def working_directory(root):
    previous = Path.cwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous)


def training_paths(tasks):
    yield "plan.json"
    yield "return.json"
    for c in tasks:
        yield f"{label(c)}/split.npz"
        for sd in c["seeds"]:
            for suffix in (f"weights_{sd}.npz", f"tuned_{sd}.npz",
                           f"logits_{sd}.npz", f"model_{sd}.json"):
                yield f"{label(c)}/{suffix}"


def train(inputs, out, cells, device):
    """Call the unmodified trainer from the new, verified input directory."""
    tasks = select(cells, device)
    assets.verify_ready(inputs, tasks)
    plan = dict(tasks=tasks)
    binding = manifest()
    out.mkdir(exist_ok=False)
    assets.write(out / "plan.json", plan)
    os.environ["HF_HOME"] = str(out / "cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import learn

    env = environment()
    if device == "cuda":
        if not learn.torch.cuda.is_available() or not learn.torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with bfloat16 support required. Use --device cpu for an FP32 run.")
        if not shutil.which("nvidia-smi"):
            raise RuntimeError("The training temperature check requires nvidia-smi")
        env["gpu"] = learn.torch.cuda.get_device_name()
        env["cuda"] = learn.torch.version.cuda
    learn.selftest()
    result = {}
    with working_directory(inputs):
        for c in tasks:
            name = label(c)
            print("Training", name, flush=True)
            folder = learn.process(c, out / name)
            result[name] = [assets.read(folder / f"model_{sd}.json")["accuracy"] for sd in c["seeds"]]
    assets.write(out / "return.json", result)
    files = {name: assets.digest(out / name) for name in training_paths(tasks)}
    assets.write(out / "complete.json", {
        "kind": "registry-training-v1", "cells": cells, "device": device,
        "files": files, "source": binding, "environment": env,
    })


def validate_training(root):
    record = assets.read(root / "complete.json")
    if record.get("kind") != "registry-training-v1":
        raise ValueError("Expected a completed output from train")
    tasks = select(record["cells"], record["device"])
    if assets.read(root / "plan.json") != {"tasks": tasks} or record["source"] != manifest():
        raise ValueError("Plan or software changed since training")
    if set(record["files"]) != set(training_paths(tasks)):
        raise ValueError("Incomplete training record")
    for name in training_paths(tasks):
        assets.check(root / name, record["files"][name])
    return tasks


def contrasts(tasks):
    for c in tasks:
        seeds = c["seeds"]
        for i, sd in enumerate(seeds):
            for eps in (.10, .03):
                yield label(c), sd, seeds[(i + 1) % 4], seeds[(i + 2) % 4], eps


def measure(training, out):
    tasks = validate_training(training)
    out.mkdir(exist_ok=False)
    import extract
    import forensics

    extract.selfcheck()
    result, files = [], {}
    for cell, sd, background, extra, eps in contrasts(tasks):
        filename = f"{sd}_{int(eps * 100)}.npz"
        target = out / filename
        if target.exists():
            raise FileExistsError(target)
        n, seconds = forensics.compute(training / cell, sd, background, extra, target, eps)
        print(cell, sd, eps, n, seconds, flush=True)
        files[filename] = assets.digest(target)
        result.append(dict(cell=cell, seed=sd, strength=eps, cases=n, seconds=seconds))
        gc.collect()
    assets.write(out / "return.json", result)
    files["return.json"] = assets.digest(out / "return.json")
    assets.write(out / "complete.json", {
        "kind": "registry-measures-v1", "training": assets.digest(training / "complete.json"),
        "cells": assets.read(training / "complete.json")["cells"],
        "source": manifest(), "files": files, "environment": environment(),
    })


def summarize(measures, out):
    """Evaluate the saved case vectors without changing them or pooling seeds."""
    import numpy as np
    import metrics

    record = assets.read(measures / "complete.json")
    if record.get("kind") != "registry-measures-v1" or record["source"] != manifest():
        raise ValueError("Expected measurements from the same software snapshot")
    tasks = select(record["cells"])
    expected = {f"{sd}_{int(100*eps)}.npz" for _, sd, _, _, eps in contrasts(tasks)}
    if set(record["files"]) != expected | {"return.json"}:
        raise ValueError("Incomplete measurement record")
    assets.check(measures / "return.json", record["files"]["return.json"])
    out.mkdir(exist_ok=False)
    files = {}
    for filename in sorted(expected):
        source = measures / filename
        assets.check(source, record["files"][filename])
        with np.load(source, allow_pickle=False) as data:
            scores = metrics.evaluate(data)
            with (out / filename).open("xb") as target:
                np.savez_compressed(target, names=data["names"], sd=data["sd"], **scores)
        files[filename] = assets.digest(out / filename)
    assets.write(out / "complete.json", {
        "kind": "registry-metrics-v1", "measures": assets.digest(measures / "complete.json"),
        "source": manifest(), "files": files, "environment": environment(),
    })


def additional(stage, inputs, training, out):
    """Replay the additional protocols through their original entry points."""
    import extract
    tasks = validate_training(training)
    assets.verify_ready(inputs, tasks)
    # The entry points resolve this pointer relative to the output parent.
    pointer = Path(os.path.relpath(training, out.parent)).as_posix()
    out.mkdir(exist_ok=False)
    assets.write(out / "files.json", {"training": pointer})
    os.environ["HF_HOME"] = str(out / "cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if stage == "stress":
        import stress as module
        filenames = ["angles.npz","power.npz"] + [f"blank_{s}.npz" for c in tasks for s in c["seeds"]]
        filenames.extend(f"export_{c['seeds'][0]}.npz" for c in tasks)
    elif stage == "utility":
        import mixture_utility as module
        filenames = [f"{s}.npz" for c in tasks for s in c["seeds"]]
    elif stage == "refine":
        import refine as module
        filenames = [f"{s}_{j}.npz" for c in tasks for s in c["seeds"] for j in range(3)]
    else:
        raise ValueError("Unknown protocol")
    extract.selfcheck()
    with working_directory(inputs):
        result = module.execute(out)
    assets.write(out / "return.json", result)
    files = {n: assets.digest(out / n) for n in filenames + ["return.json", "files.json"]}
    assets.write(out / "complete.json", {
        "kind": f"registry-{stage}-v1", "training": assets.digest(training / "complete.json"),
        "source": manifest(), "files": files, "environment": environment(),
    })


def cli(argv=None):
    if not __debug__:
        raise RuntimeError("Use standard Python without -O or PYTHONOPTIMIZE")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("plan", "show numbered cells without downloading or training"),
        ("fetch", "stage selected inputs in a new directory, optionally from local archives"),
        ("verify", "verify prepared inputs without training"),
        ("train", "fit four adapters in each selected cell"),
        ("measure", "measure the complete output of a train command"),
        ("metrics", "save case-level ranking and bound diagnostics from measure"),
        ("stress", "evaluate the angle grid, null simulations and dense exports"),
        ("utility", "evaluate the paired clean and marked mixtures"),
        ("refine", "run the secondary experiment with fresh keys"),
        ("run", "train and measure in separate subdirectories"),
    ):
        command = sub.add_parser(name, help=help_text)
        if name not in ("measure", "metrics", "stress", "utility", "refine"):
            command.add_argument("--cell", action="append", type=int, choices=range(1, len(TASKS) + 1),
                                 help="repeat for multiple cells, omit for all")
        if name not in ("plan", "verify"):
            command.add_argument("--out", type=Path, required=True, help="new directory in an existing parent")
        if name in ("train", "run", "verify", "stress", "utility", "refine"):
            command.add_argument("--inputs", type=Path, required=True)
        if name in ("train", "run"):
            command.add_argument("--device", choices=("cpu", "cuda"), required=True)
        if name == "fetch":
            command.add_argument("--source", type=Path, help="offline archive tree, disables downloads")
        if name in ("measure", "stress", "utility", "refine"):
            command.add_argument("--training", type=Path, required=True)
        if name == "metrics":
            command.add_argument("--measures", type=Path, required=True)
        if name == "run":
            command.add_argument("--extended", action="store_true",
                                 help="also compute metrics, stress controls and paired utility")
    args = parser.parse_args(argv)
    check_plan()
    if hasattr(args, "out"):
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(f"Choose a fresh directory: {args.out}")
        out = args.out.parent.resolve(strict=True) / args.out.name
    if args.command == "measure":
        measure(args.training.resolve(strict=True), out)
        return
    if args.command == "metrics":
        summarize(args.measures.resolve(strict=True), out)
        return
    if args.command in ("stress", "utility", "refine"):
        additional(args.command, args.inputs.resolve(strict=True), args.training.resolve(strict=True), out)
        return
    cells = sorted(args.cell) if args.cell else list(range(1, len(TASKS) + 1))
    tasks = select(cells)
    if args.command == "plan":
        for i, c in zip(cells, tasks):
            print(i, label(c), "train/test", c["ntrain"], c["ntest"], "seeds", *c["seeds"])
        print("Measurement files", sum(1 for _ in contrasts(tasks)))
    elif args.command == "fetch":
        assets.acquire(out, tasks, args.source.resolve(strict=True) if args.source else None)
    elif args.command == "verify":
        assets.verify_ready(args.inputs.resolve(strict=True), tasks)
    elif args.command == "train":
        train(args.inputs.resolve(strict=True), out, cells, args.device)
    elif args.command == "run":
        inputs = args.inputs.resolve(strict=True)
        out.mkdir(exist_ok=False)
        train(inputs, out / "training", cells, args.device)
        measure(out / "training", out / "measures")
        if args.extended:
            summarize(out / "measures", out / "metrics")
            for stage in ("stress", "utility"):
                additional(stage, inputs, out / "training", out / stage)


if __name__ == "__main__":
    cli()
