"""Paired, test-only utility of marked and unmarked LoRA mixtures.

Every case uses the classifier trained with the next-seed background H.
Only the target D is personalized. No logits from other runs are read.
"""
from pathlib import Path
import gc
import json
import time

import numpy as np
from detector import combine, loadpairs, recode
from mark import compact, issue


STRENGTH = .10
CONDITIONS = (
    # name, target coefficient, quantization, retained rank, target module count
    ("f8_100",    .10, 8, None, None),
    ("support_4", .10, 8, None, 4),
    ("r8_100",    .10, 0, 8,    None),
    ("f8_250",    .25, 8, None, None),
    ("r8_250",    .25, 0, 8,    None),
)


def test_rows(split, lines):
    """Reconstruct saved test order without retokenizing or sampling training data."""
    indices, labels = split["test"], split["label"]
    ntrain = len(split["train"])
    if (indices.ndim != 1 or labels.ndim != 1 or indices.dtype.kind not in "iu"
            or labels.dtype.kind not in "iu" or len(labels) != ntrain + len(indices)
            or len(indices) < 4 or np.min(indices) < 0 or np.min(labels) < 0):
        raise ValueError("Invalid saved split")
    expected = labels[ntrain:]
    positions = {int(i): j for j, i in enumerate(indices)}
    if len(positions) != len(indices):
        raise ValueError("Duplicate test row index")
    rows = [None] * len(indices)
    for i, line in enumerate(lines):
        if i not in positions:
            continue
        j = positions[i]
        item = json.loads(line)
        if (type(item["label"]) is not int or item["label"] != expected[j]
                or not isinstance(item["text"], str) or not item["text"].strip()):
            raise ValueError(f"Changed test row or label at index {i}")
        rows[j] = (i, item["text"], item["label"])
    if any(r is None for r in rows):
        raise ValueError("A saved test index is absent from the corpus")
    return rows, int(labels.max()) + 1


def cases(D, H, sd):
    """Same stream-zero keys, module order and recoding as the attribution cases."""
    n = len(D)
    if n != len(H) or n < 4:
        raise ValueError("Unexpected number of modules")
    order = np.random.default_rng([10427, sd]).permutation(n)
    yield "clean_H", H, np.zeros(n, dtype=bool), 0., False
    target = [issue(compact(*pair), sd * 1000 + j, STRENGTH) for j, pair in enumerate(D)]
    for marked, pairs in ((True, target), (False, D)):
        for name, amount, bits, top, keep in CONDITIONS:
            selected = np.zeros(n, dtype=bool)
            selected[order[:keep]] = True
            mixed = []
            for j, (x, y) in enumerate(zip(pairs, H)):
                pair = combine([(amount, x), (1. - amount, y)]) if selected[j] else y
                # Unsupported modules are also recoded in support_4.
                mixed.append(recode(pair, bits, top))
            yield name if marked else "plain_" + name, mixed, selected, amount, marked


def install_head(net, head, bias, classes):
    import torch
    if (head.shape != (classes, net.fc.in_features) or bias.shape != (classes,)
            or not np.isfinite(head).all() or not np.isfinite(bias).all()):
        raise ValueError("Invalid background classifier")
    # A test split can lack a high-numbered class. Preserve every trained logit.
    net.fc.out_features = classes
    for attr, array in (("weight", head), ("bias", bias)):
        current = getattr(net.fc, attr)
        value = torch.as_tensor(array, device=current.device, dtype=current.dtype)
        setattr(net.fc, attr, torch.nn.Parameter(value, requires_grad=False))


def install(net, pairs, balanced):
    """Keep native rank for H, allow rank doubling after a full-rank merge."""
    import torch
    if len(pairs) != len(net.parts):
        raise ValueError("Module count mismatch")
    for layer, (b, a) in zip(net.parts.values(), pairs):
        k = len(a)
        if (not 0 < k <= 16 or b.shape != (layer.b.shape[0], k)
                or a.shape != (k, layer.a.shape[1])
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("Invalid mixture factors")
        if layer.a.shape[0] != k:
            layer.a = torch.nn.Parameter(layer.a.new_empty(a.shape), requires_grad=False)
            layer.b = torch.nn.Parameter(layer.b.new_empty(b.shape), requires_grad=False)
        if balanced:
            # Mirror learn.process/workout. Add.put divides its first factor by 2.
            layer.put(b * np.sqrt(2.), a / np.sqrt(2.))
        else:
            layer.put(b, a)


def synchronize(device):
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def evaluate(net, cache, mask, y, device, batch):
    import torch
    from learn import batches
    with torch.no_grad():
        pred = torch.cat([net(cache[g].to(device), mask[g].to(device)).cpu()
                          for g in batches(len(y), batch)])
        if pred.shape != (len(y), net.fc.out_features) or not torch.isfinite(pred).all():
            raise ValueError("Invalid logits")
        correct = int((pred.argmax(1) == y).sum().item())
        loss = torch.nn.functional.cross_entropy(pred.double(), y).item()
    return pred.numpy(), correct, loss


def run_seed(folder, where, sd, bg, net, cache, mask, y, indices, classes, c):
    import learn
    started = time.perf_counter()
    device = c["device"]
    D, H = [loadpairs(folder / f"weights_{i}.npz") for i in (sd, bg)]
    if len(D) != 4 * c["depth"] or any(len(a) != c["rank"] for b, a in D + H):
        raise ValueError("Unexpected training rank or depth")
    with np.load(folder / f"weights_{bg}.npz", allow_pickle=False) as data:
        install_head(net, data["head"], data["bias"], classes)
    names, logits, correct, losses, durations, install_times = [], [], [], [], [], []
    supports, ranks, strengths, coefficients = [], [], [], []
    stream = cases(D, H, sd)
    for i in range(1 + 2 * len(CONDITIONS)):
        learn.thermal(device)
        synchronize(device)
        t = time.perf_counter()
        name, pair, support, amount, marked = next(stream)
        install(net, pair, balanced=(name != "clean_H"))
        synchronize(device)
        tick = time.perf_counter()
        pred, hits, loss = evaluate(net, cache, mask, y, device, c["batch"])
        synchronize(device)
        durations.append(time.perf_counter() - tick)
        install_times.append(tick - t)
        logits.append(pred)
        names.append(name)
        correct.append(hits)
        losses.append(loss)
        strengths.append(STRENGTH if marked else 0.)
        coefficients.append(amount)
        supports.append(support)
        ranks.append([len(a) for b, a in pair])
        learn.log(folder.name, sd, "background", bg, name, hits, len(y), "seconds", round(durations[-1], 3))
    n = len(CONDITIONS)
    if names[n+1:] != ["plain_" + x for x in names[1:n+1]]:
        raise RuntimeError("Paired order mismatch")
    accuracy = np.asarray(correct, dtype=float) / len(y)
    gain = accuracy[1:n+1] - accuracy[n+1:]
    output = where / f"{sd}.npz"
    with output.open("xb") as stream_out:
        np.savez_compressed(
            stream_out, names=names, sd=sd, background=bg, test=indices, label=y.numpy(),
            logits=np.stack(logits), correct=correct, accuracy=accuracy, cross_entropy=losses,
            gain=gain, support=np.stack(supports), ranks=ranks, strength=strengths,
            coefficient=coefficients, seconds=durations, setup_seconds=install_times,
        )
    return dict(cell=folder.name, seed=sd, background=bg, ntest=len(y), output=output.name,
                accuracy=dict(zip(names, accuracy.tolist())),
                gain=dict(zip(names[1:n+1], gain.tolist())), inference_seconds=sum(durations),
                seconds=time.perf_counter() - started)


def run_cell(c, folder, where):
    import learn
    import torch
    device = c["device"]
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with bfloat16 support required")
        torch.cuda.reset_peak_memory_stats()
    learn.thermal(device)
    t = time.perf_counter()
    text = Path("data/text") / c["dataset"] / "test.jsonl"
    with np.load(folder / "split.npz", allow_pickle=False) as split, text.open(encoding="utf-8") as lines:
        rows, classes = test_rows(split, lines)
    if len(rows) > c["ntest"]:
        raise ValueError("More test rows than requested")
    indices = np.asarray([i for i, _, _ in rows], dtype=np.int64)
    # learn.prepare compares the training token set with the test set. The
    # training set here is empty. Preserve the saved test order and batch size.
    net, cache, mask, y, sim = learn.prepare(c, [], rows)
    net.eval().requires_grad_(False)
    if (len(cache) != len(rows) or len(mask) != len(rows)
            or not np.array_equal(y.numpy(), [v for _, _, v in rows])):
        raise RuntimeError("Test cache and labels disagree")
    synchronize(device)
    prep = time.perf_counter() - t
    seeds = c["seeds"]
    results = []
    for i, sd in enumerate(seeds):
        record = run_seed(folder, where, sd, seeds[(i+1) % 4], net, cache, mask, y,
                          indices, classes, c)
        record.update(prefix_check=sim, cell_prepare_seconds=prep)
        results.append(record)
    if device == "cuda":
        peak = int(torch.cuda.max_memory_allocated())
        for record in results:
            record["cell_peak_cuda_bytes"] = peak
    return results


def execute(where):
    """Read the declared training directory and write one new NPZ per target."""
    import torch
    where = Path(where)
    config = json.loads((where / "files.json").read_text(encoding="utf-8"))
    source = where.parent / config["training"]
    tasks = json.loads((source / "plan.json").read_text(encoding="utf-8"))["tasks"]
    seeds = [s for c in tasks for s in c["seeds"]]
    if (not tasks or any(len(c["seeds"]) != 4 or c["rank"] != 8 or c["depth"] != 4 for c in tasks)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected four unique training seeds per rank-eight, four-block cell")
    for sd in seeds:
        if (where / f"{sd}.npz").exists():
            raise FileExistsError(f"{sd}.npz")
    results = []
    for c in tasks:
        folder = source / (c["dataset"] + "_" + c["model"])
        results.extend(run_cell(c, folder, where))
        gc.collect()
        if c["device"] == "cuda":
            torch.cuda.empty_cache()
    return results
