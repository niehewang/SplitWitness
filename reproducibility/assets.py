"""Acquire the declared public inputs in a fresh directory and check their bytes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.error import URLError
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
if __package__:
    from .config import SPEC, PLAN
else:
    from config import SPEC, PLAN


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(path, expected, size=None):
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        raise ValueError(f"Missing or incorrect size: {path}")
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def copy_checked(source, dest, expected):
    check(source, expected)
    with source.open("rb") as stream, dest.open("xb") as output:
        shutil.copyfileobj(stream, output, 1 << 20)


def obtain(repository, name, item, dest):
    # Some mirrors expose the current revision only. Accept it solely if
    # its complete byte count and SHA-256 match the immutable specification.
    last = None
    for revision in (item["revision"], "master"):
        url = f"https://www.modelscope.cn/models/{repository}/resolve/{revision}/{name}"
        try:
            with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
                tmp = Path(scratch) / "download"
                with urlopen(url, timeout=300) as response, tmp.open("xb") as stream:
                    while chunk := response.read(1 << 20):
                        stream.write(chunk)
                        if stream.tell() > item["bytes"]:
                            raise ValueError("oversized response")
                check(tmp, item["sha256"], item["bytes"])
                if dest.exists():
                    raise FileExistsError(dest)
                tmp.rename(dest)
                return
        except (URLError, TimeoutError, ValueError) as exc:
            last = exc
    raise RuntimeError(f"Could not verify {repository}/{name}. See offline staging.") from last


def ag_exclusions(directory):
    """Reconstruct the original development split using only local AG News files."""
    import numpy as np

    def examples(split):
        with (directory / (split + ".jsonl")).open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                key = " ".join(row["text"].casefold().split())
                yield i, key, int(row["label"])

    rng = np.random.default_rng(403)

    def draw(rows, size, excluded):
        groups = {}
        seen = set()
        for i, key, label in rows:
            if not key or key in seen or key in excluded:
                continue
            seen.add(key)
            groups.setdefault(label, []).append(i)
        for indexes in groups.values():
            rng.shuffle(indexes)
        chosen = []
        while len(chosen) < size:
            before = len(chosen)
            for label in rng.permutation(sorted(groups)):
                if groups[label]:
                    chosen.append(groups[label].pop())
                if len(chosen) == size:
                    break
            if before == len(chosen):
                raise ValueError("Insufficient unique AG News rows")
        rng.shuffle(chosen)
        return np.asarray(chosen, dtype="<i4")

    test_rows = list(examples("test"))
    test = draw(test_rows, 256, set())
    train = draw(examples("train"), 768, {text for _, text, _ in test_rows})
    return {"train": train, "test": test}


def check_exclusions(path):
    """Compare canonical index bytes independently of ZIP metadata and compression."""
    import numpy as np
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {"train", "test"}:
            raise ValueError("Unexpected AG News exclusion members")
        for split, count in (("train", 768), ("test", 256)):
            values = saved[split]
            if values.shape != (count,) or values.dtype != np.dtype("<i4"):
                raise ValueError("Unexpected AG News exclusion array")
            if hashlib.sha256(values.tobytes()).hexdigest() != SPEC["ag_exclusions"][split]:
                raise ValueError("Incorrect AG News exclusion indices")


def prepare_exclusions(root):
    import numpy as np
    for split, spec in SPEC["text"]["agnews"].items():
        check(root / "data/text/agnews" / (split + ".jsonl"), spec["sha256"], spec["bytes"])
    result = ag_exclusions(root / "data/text/agnews")
    path = root / "ag_holdout.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, **result)
    check_exclusions(path)


def components(tasks):
    return (sorted({c["dataset"] for c in tasks}), sorted({c["model"] for c in tasks}))


def verify(root, tasks):
    import textdata

    datasets, models = components(tasks)
    if "agnews" in datasets:
        check_exclusions(root / "ag_holdout.npz")
    for ds in datasets:
        textdata.verify(ds, root / "data/text")
        for part, info in SPEC["text"][ds].items():
            path = root / "data/text" / ds / (part + ".jsonl")
            check(path, info["sha256"], info["bytes"])
        print("Checked", ds, flush=True)
    for model in models:
        directory = root / "data/models" / model
        files = SPEC["models"][model]["files"]
        if {p.name for p in directory.iterdir()} != set(files):
            raise ValueError(f"Unexpected model directory contents: {model}")
        for name, item in files.items():
            check(directory / name, item["sha256"], item["bytes"])
        print("Checked", model, flush=True)


def acquire(root, tasks, source=None):
    """Use a caller-supplied archive tree or fetch explicitly from public sources."""
    import textdata

    datasets, models = components(tasks)
    root.mkdir(exist_ok=False)
    textdir = root / "data/text"
    if source is not None:
        (textdir / "source").mkdir(parents=True)
    for ds in datasets:
        if source is not None:
            for name, (_, sha) in textdata.SOURCES[ds].items():
                copy_checked(source / "text/source" / name, textdir / "source" / name, sha)
        print("Preparing", ds, flush=True)
        textdata.convert(ds, root=textdir, fetch=source is None)
        if ds == "agnews":
            prepare_exclusions(root)
    for model in models:
        directory = root / "data/models" / model
        directory.mkdir(parents=True)
        spec = SPEC["models"][model]
        for name, item in spec["files"].items():
            print("Preparing", model, name, flush=True)
            if source is None:
                obtain(spec["repository"], name, item, directory / name)
            else:
                copy_checked(source / "models" / model / name, directory / name, item["sha256"])
    verify(root, tasks)
    write(root / "complete.json", {"kind": "registry-inputs-v1", "datasets": datasets, "models": models})


def verify_ready(root, tasks):
    if read(root / "complete.json").get("kind") != "registry-inputs-v1":
        raise ValueError("Expected an input directory produced by fetch")
    verify(root, tasks)
