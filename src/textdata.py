"""Rebuild the five plain-text datasets from the pinned archives.

The converter preserves official partitions and source row order. No model,
tokenizer or network access is needed to read the resulting JSONL files.
Run with --fetch to obtain missing public archives and --verify for a
read-only digest check of completed conversions.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1] / "data" / "text"
SIZES = {
    "banking77": {"train": 10003, "test": 3080},
    "clinc150": {"train": 15000, "validation": 3000, "test": 4500},
    "agnews": {"train": 120000, "test": 7600},
    "dbpedia": {"train": 560000, "test": 70000},
    "massive": {"train": 11514, "validation": 2033, "test": 2974},
}
N_CLASSES = {"banking77": 77, "clinc150": 150, "agnews": 4, "dbpedia": 14, "massive": 60}
FIXED_NAMES = {
    "agnews": ["World", "Sports", "Business", "Sci/Tech"],
    "dbpedia": [
        "Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder",
        "MeanOfTransportation", "Building", "NaturalPlace", "Village", "Animal",
        "Plant", "Album", "Film", "WrittenWork",
    ],
}
BANK = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
NEWS = "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/"
DBP = "https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/9abd46cf7fc8b4c64290f26993c540b92aa145ac/dbpedia_14/"
SOURCES = {
    "banking77": {
        "banking77-categories.json": (BANK + "categories.json", "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63"),
        "banking77-train.csv": (BANK + "train.csv", "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"),
        "banking77-test.csv": (BANK + "test.csv", "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"),
    },
    "clinc150": {
        "clinc150-full.json": ("https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json", "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"),
    },
    "massive": {
        "massive-1.0.tar.gz": ("https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz", "7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8"),
    },
    "agnews": {
        "agnews-train.parquet": (NEWS + "train-00000-of-00001.parquet", "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee"),
        "agnews-test.parquet": (NEWS + "test-00000-of-00001.parquet", "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb"),
    },
    "dbpedia": {
        "dbpedia-train.parquet": (DBP + "train-00000-of-00001.parquet", "0640e4664a99cc94c47db1d7b2e01c14455d5bbecb8183ad1f93bde59f3f28ee"),
        "dbpedia-test.parquet": (DBP + "test-00000-of-00001.parquet", "05fed41640e97f93ffd442757f6a84170348cf0c7500ecbda9e95ddcd928c631"),
    },
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _inputs(dataset, source, fetch):
    records = {}
    for file, (url, digest) in SOURCES[dataset].items():
        target = source / file
        if fetch and not target.exists():
            source.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".partial")
            with urllib.request.urlopen(url, timeout=300) as r, tmp.open("xb") as f:
                while chunk := r.read(1024 * 1024):
                    f.write(chunk)
            if sha(tmp) != digest:
                raise ValueError(f"Downloaded bytes disagree with the frozen archive for {file}")
            tmp.rename(target)
        if sha(target) != digest:
            raise ValueError(f"Input digest mismatch for {file}")
        records[file] = {"url": url, "sha256": digest, "bytes": target.stat().st_size}
    return records


def _parquet(file, dataset):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(file).iter_batches(batch_size=4096, use_threads=False):
        for row in batch.to_pylist():
            if dataset == "dbpedia":
                text = row["title"].strip() + " " + row["content"].strip()
            else:
                text = row["text"]
            yield text, row["label"]


def _bank(file, index):
    with file.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            yield row["text"], index[row["category"]]


def _intent_rows(dataset, source):
    if dataset == "clinc150":
        # The official out-of-scope partitions are outside the 150-way task.
        raw = json.loads((source / "clinc150-full.json").read_text("utf-8"))
        return {"train": raw["train"], "validation": raw["val"], "test": raw["test"]}
    records = {"train": [], "validation": [], "test": []}
    with tarfile.open(source / "massive-1.0.tar.gz", "r|gz") as arc:
        for member in arc:
            if member.name == "1.0/data/en-US.jsonl":
                for line in arc.extractfile(member):
                    row = json.loads(line)
                    if row["locale"] != "en-US":
                        raise ValueError("Wrong language in MASSIVE")
                    part = row["partition"]
                    records["validation" if part == "dev" else part].append((row["utt"], row["intent"]))
                break
    return records


def _reader(dataset, source):
    if dataset in FIXED_NAMES:
        return FIXED_NAMES[dataset], lambda s: _parquet(source / f"{dataset}-{s}.parquet", dataset)
    if dataset == "banking77":
        names = json.loads((source / "banking77-categories.json").read_text("utf-8"))
        ids = {v: i for i, v in enumerate(names)}
        return names, lambda s: _bank(source / f"banking77-{s}.csv", ids)
    splits = _intent_rows(dataset, source)
    names = sorted({cat for _, cat in splits["train"]})
    ids = {v: i for i, v in enumerate(names)}
    return names, lambda s: ((text, ids[cat]) for text, cat in splits[s])


def _line(text, label):
    return (json.dumps({"text": text, "label": label}, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def convert(dataset, root=ROOT, fetch=False):
    root = Path(root)
    source = root / "source"
    out = root / dataset
    info = {"dataset": dataset, "sources": _inputs(dataset, source, fetch),
            "splits": {}, "converter_sha256": sha(Path(__file__))}
    names, read = _reader(dataset, source)
    n = N_CLASSES[dataset]
    if len(set(names)) != n or len(names) != n:
        raise ValueError(f"Unexpected class vocabulary for {dataset}")
    info["labels"] = names
    out.mkdir(parents=True, exist_ok=False)
    earlier = set()
    for split, expected in SIZES[dataset].items():
        hist = Counter()
        overlap = 0
        local = set()
        path = out / f"{split}.jsonl"
        with path.open("xb") as f:
            for text, label in read(split):
                if not isinstance(text, str) or not text.strip() or type(label) is not int or not 0 <= label < n:
                    raise ValueError(f"Invalid input in {dataset}/{split}")
                hist[label] += 1
                key = hashlib.sha256(" ".join(text.casefold().split()).encode("utf-8")).digest()
                overlap += int(key in earlier)
                local.add(key)
                f.write(_line(text, label))
        rows = sum(hist.values())
        if rows != expected or (split == "train" and len(hist) != n):
            raise ValueError(f"Unexpected row count or missing training labels in {dataset}/{split}")
        info["splits"][split] = {
            "rows": rows, "class_counts": [hist[i] for i in range(n)],
            "sha256": sha(path), "bytes": path.stat().st_size,
            "extra_normalized_rows": rows - len(local), "rows_also_in_earlier_splits": overlap,
        }
        earlier.update(local)
    with (out / "manifest.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return info


def verify(dataset, root=ROOT):
    directory = Path(root) / dataset
    info = json.loads((directory / "manifest.json").read_text("utf-8"))
    if info["dataset"] != dataset or len(info["labels"]) != N_CLASSES[dataset]:
        raise ValueError("Unexpected dataset manifest")
    for split, n in SIZES[dataset].items():
        path = directory / f"{split}.jsonl"
        if info["splits"][split]["rows"] != n or sha(path) != info["splits"][split]["sha256"]:
            raise ValueError(f"Unexpected converted data in {dataset}/{split}")
    return info


def load(dataset, split="train", root=ROOT):
    """Load a converted split as two lists, after checking file identity."""
    if dataset not in SIZES or split not in SIZES[dataset]:
        raise ValueError("Unrecognized dataset or partition")
    directory = Path(root) / dataset
    path = directory / f"{split}.jsonl"
    expected = json.loads((directory / "manifest.json").read_text("utf-8"))["splits"][split]
    if sha(path) != expected["sha256"]:
        raise ValueError("Split digest mismatch")
    texts, labels = [], []
    with path.open(encoding="utf-8") as f:
        for raw in f:
            row = json.loads(raw)
            texts.append(row["text"])
            labels.append(row["label"])
    if len(texts) != SIZES[dataset][split]:
        raise ValueError("Split row count mismatch")
    return texts, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dataset", action="append", choices=list(SIZES))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name in args.dataset or SIZES:
        report = verify(name, args.root) if args.verify else convert(name, args.root, args.fetch)
        print(name, {s: r["rows"] for s, r in report["splits"].items()}, flush=True)
