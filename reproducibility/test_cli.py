"""Offline tests of staging, scheduling, and isolation with synthetic files only."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import run
else:
    import run
import textdata


def sha(data):
    return hashlib.sha256(data).hexdigest()


def entry(data):
    return {"sha256": sha(data), "bytes": len(data)}


class Interface(unittest.TestCase):
    def test_source_closure(self):
        external = set("gc os sys time math operator json fractions functools pathlib typing itertools "
                       "collections csv random hashlib urllib tarfile argparse unittest numpy scipy "
                       "transformers torch safetensors pyarrow".split())
        for name in run.SOURCES:
            path = run.SRC / (name + ".py")
            tree = ast.parse(path.read_bytes(), filename=path.name)
            imports = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imports.add(node.module.split(".")[0])
            allowed = external | {"__future__", "subprocess"} | set(run.SOURCES)
            self.assertFalse(imports - allowed, (name, imports - allowed))

    def test_schedule(self):
        run.check_plan()
        self.assertEqual(len(run.TASKS), 8)
        rounds = list(run.contrasts(run.select()))
        self.assertEqual(len(rounds), 64)
        self.assertEqual(len({(sd, eps) for _, sd, h, j, eps in rounds}), 64)
        for row in run.TASKS:
            seeds = row["seeds"]
            for i, x in enumerate(seeds):
                pair = [q for q in rounds if q[1] == x]
                self.assertEqual(pair, [(run.label(row), x, seeds[(i+1)%4], seeds[(i+2)%4], eps)
                                        for eps in (.10, .03)])
        for bad in ([], [1, 1], [0], [-1], [9]):
            with self.assertRaises(ValueError):
                run.select(bad)

    def test_indices_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for split, n in (("train", 1000), ("test", 300)):
                with (folder / (split + ".jsonl")).open("w", encoding="utf-8") as stream:
                    for i in range(n):
                        text = f"{split} {i}"
                        if split == "train" and i == 0:
                            text = "   TEST   1 "
                        stream.write(json.dumps({"text": text, "label": i % 4}) + "\n")
            arrays = run.assets.ag_exclusions(folder)
            self.assertNotIn(0, arrays["train"])
            again = run.assets.ag_exclusions(folder)
            for split, size in (("train", 768), ("test", 256)):
                self.assertEqual(arrays[split].shape, (size,))
                self.assertEqual(len(set(arrays[split])), size)
                np.testing.assert_array_equal(arrays[split], again[split])

    def test_synthetic_pipeline_and_integrity(self):
        with tempfile.TemporaryDirectory(dir=run.HERE) as tmp, run.working_directory(Path(tmp)):
            root = Path(tmp)
            src = root / "archives"
            ds = "clinc150"
            model = run.TASKS[0]["model"]
            raw = {"train": [["foo", "X"], ["bar", "Y"]], "val": [["baz", "X"]], "test": [["qux", "Y"]]}
            archive = json.dumps(raw).encode()
            source_dir = src / "text/source"
            source_dir.mkdir(parents=True)
            (source_dir / "clinc150-full.json").write_bytes(archive)
            sizes = {"train": 2, "validation": 1, "test": 1}
            expected = {name: entry(b"".join(textdata._line(s, int(y == "Y")) for s, y in raw[part]))
                        for name, part in zip(sizes, ("train", "val", "test"))}
            placeholder = b"synthetic"
            folder = src / "models" / model
            folder.mkdir(parents=True)
            (folder / "config.json").write_bytes(placeholder)
            descriptor = {"repository": "synthetic", "files": {"config.json": entry(placeholder)}}
            calls = []

            def mock_train(c, out):
                self.assertEqual(Path.cwd(), root / "prepared")
                self.assertEqual(c, dict(run.TASKS[0], device="cpu"))
                out.mkdir()
                for file in run.training_paths([c]):
                    if "/" in file:
                        run.assets.write(out.parent / file, {"accuracy": {}})
                return out

            def mock_compute(sfolder, seed, background, extra, output, eps):
                calls.append((sfolder.name, seed, background, extra, eps))
                self.assertTrue((sfolder / f"weights_{background}.npz").is_file())
                self.assertFalse(output.exists())
                truth = np.zeros((1, 32, 16), dtype=np.uint8)
                truth[0, 0, 1] = 1
                np.savez(output, names=["toy"], sd=seed, p=np.ones(truth.shape), mask=truth,
                         L=np.zeros((1, 32), dtype=int), rank_toy=np.zeros((1, 32)))
                return 1, 0.

            def mock_stage(out):
                self.assertEqual(Path.cwd(), root / "prepared")
                training = out.parent / run.assets.read(out / "files.json")["training"]
                self.assertEqual(training.resolve(), root / "example/training")
                seeds = run.TASKS[0]["seeds"]
                files = ([f"{s}.npz" for s in seeds] if out.name == "utility" else
                         ["angles.npz", "power.npz", f"export_{seeds[0]}.npz"] + [f"blank_{s}.npz" for s in seeds])
                for name in files:
                    (out / name).write_bytes(placeholder)
                return {"synthetic": True}

            modules = {
                "learn": SimpleNamespace(selftest=lambda: None, process=mock_train),
                "extract": SimpleNamespace(selfcheck=lambda: None),
                "forensics": SimpleNamespace(compute=mock_compute),
                "stress": SimpleNamespace(execute=mock_stage),
                "mixture_utility": SimpleNamespace(execute=mock_stage),
            }
            with patch.dict(textdata.SIZES, {ds: sizes}), patch.dict(textdata.N_CLASSES, {ds: 2}), \
                    patch.dict(textdata.SOURCES, {ds: {"clinc150-full.json": ("unused", sha(archive))}}), \
                    patch.dict(run.assets.SPEC["text"], {ds: expected}), \
                    patch.dict(run.assets.SPEC["models"], {model: descriptor}), \
                    patch.dict(sys.modules, modules), patch.dict(os.environ), \
                    patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network access")):
                fetch = ["fetch", "--source", "archives", "--out", "prepared", "--cell", "1"]
                execute = ["run", "--inputs", "prepared", "--out", "example", "--device", "cpu",
                           "--cell", "1", "--extended"]
                run.cli(fetch)
                run.cli(["verify", "--inputs", "prepared", "--cell", "1"])
                run.cli(execute)
                self.assertEqual(calls, list(run.contrasts(run.select([1]))))
                self.assertEqual(Path.cwd(), root)
                for repeat in (fetch, execute):
                    with self.assertRaises(FileExistsError):
                        run.cli(repeat)
                self.assertEqual(len(run.assets.read(root / "example/measures/return.json")), 8)
                for stage in ("utility", "stress", "metrics"):
                    self.assertTrue((root / "example" / stage / "complete.json").is_file())
                with np.load(root / "example/metrics/12001_10.npz", allow_pickle=False) as result:
                    self.assertEqual(result["rank_toy"][0], 1/32)
                    self.assertTrue(result["reject"][0])
                (root / "example/training/return.json").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    run.cli(["measure", "--training", "example/training", "--out", "new-measures"])
                self.assertFalse((root / "new-measures").exists())
                (root / "prepared/data/models" / model / "config.json").write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "incorrect size"):
                    run.cli(["verify", "--inputs", "prepared", "--cell", "1"])


if __name__ == "__main__":
    unittest.main()
