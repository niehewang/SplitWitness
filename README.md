# SplitWitness

**Forensic Attribution of Partial Reuse in Licensed Language Model Adapters**

Several recipients can hold marked copies of the same LoRA adapter. A later model may reuse only a few matrices from one copy and mix them with other updates. SplitWitness asks two questions. Which registered copies contributed? Within a set of positions chosen for inspection, how many positions have evidence of that contribution?

[Quick check](#quick-check) · [Training and measurement](#training-and-measurement) · [Protocol and input sources](reproducibility/README.md) · [Scope](#scope)

## Method

1. **Issue a copy.** Add a random direction orthogonal to the clean update's row space while preserving its column space and rank. Register an independent direction for every recipient and matrix position.
2. **Measure interference.** Split the suspect update into components inside and outside the clean column space. Use the outside component to estimate interference directions that are also present in the inside component.
3. **Test a registered direction.** Project the residual and the key into the same retained space. Compute a spherical tail probability and correct for searching over projection limits.
4. **Report a count.** Apply an ordered family of thresholds across registered positions. The resulting lower counts support inspection of subsets after observing the evidence, subject to the assumptions below. A ranking alone has a different interpretation.

## Quick check

Use a fresh 64-bit Python environment at the repository root. The interface and numerical checks require only NumPy and SciPy. The plan and tests use local synthetic fixtures. They do not fetch a model, train an adapter or contact a network service.

```sh
python -m pip install numpy==1.26.4 scipy==1.13.1
python -B tools/check.py
```

The check compiles the Python sources in memory, verifies the source layout and runs deterministic checks on algebra, input staging and scheduling. Run it before creating any experiment directories. Keep Python assertions enabled. The full training dependencies are listed separately in [requirements.txt](reproducibility/requirements.txt).

## Training and measurement

The planned grid pairs BGE-small-en-v1.5 and Qwen3-0.6B with CLINC150, AG News, MASSIVE en-US and DBpedia-14. Each task uses four initializations. A fitted adapter updates four positions in each of the final four blocks. These are protocol settings. This repository contains source code and instructions only.

Install a compatible PyTorch build and the remaining packages using the [installation guide](reproducibility/README.md#installation). Display the plan before acquiring any resources.

```sh
python -B reproducibility/run.py plan
```

After checking the source terms, this example acquires the inputs for a single cell. Choose new directory names for every run. The `fetch` command uses the network unless given an offline archive directory with `--source`.

```sh
python -B reproducibility/run.py fetch --cell 1 --out inputs-small
python -B reproducibility/run.py verify --cell 1 --inputs inputs-small
python -B reproducibility/run.py run --cell 1 --inputs inputs-small --device cpu --out trial-small
```

The [full protocol](reproducibility/README.md) covers CUDA, separate training and measurement, stress controls, paired utility and fresh registries. The command line writes all measured values locally. Exact configurations, upstream revisions and resource hashes are in [config.py](reproducibility/config.py).

**AG News exclusions.** To keep the development and evaluation samples separate, the input preparation code reconstructs the excluded rows from the authorized AG News partitions. It uses the original split order, normalization, sampling seed and class-balanced selection. It checks the result before training. No exclusion indices are distributed. A missing resource or a changed partition can prevent exact reconstruction. Other cells do not depend on an AG News download.

## Code map

| Source | Role |
| --- | --- |
| [reproducibility/run.py](reproducibility/run.py) | Select cells, check inputs, train and measure |
| [src/learn.py](src/learn.py) | Sample text and fit low-rank adapters |
| [src/mark.py](src/mark.py) | Issue copies in the complement of the clean row space |
| [src/extract.py](src/extract.py) and [src/detector.py](src/detector.py) | Estimate interference and compute corrected directional evidence |
| [src/envelope.py](src/envelope.py) | Calibrate simultaneous count bounds |
| [src/forensics.py](src/forensics.py) and [src/metrics.py](src/metrics.py) | Construct cases and score attribution and coverage |
| [src/refine.py](src/refine.py) | Compare projection and allocation rules on fresh registrations |

## Scope

The verifier needs aligned updates, a trusted clean anchor and the original registry. Merged weights also require a matching base. The statistical guarantee concerns one suspect record. For each tested recipient it assumes a complete potential background independent of that recipient's keys. Searching over multiple records requires separate error control. Knowledge of the clean row space can permit exact removal of the mark.

Use the deterministic seeds only for experiments. A forensic count does not decide legal ownership or infringement. Data, checkpoints, registration material, original measurements and plots are absent. Reproducing measurements requires acquiring authorized inputs and running the code. Hardware, precision and library versions can affect numerical results.

## Attribution and terms

See [source credits and access terms](reproducibility/README.md#scope-attribution-and-rights) for the datasets and backbones. Follow the applicable terms for every third-party resource. Cite the software using [CITATION.cff](CITATION.cff) and identify the exact revision you used. No software license is granted with this source snapshot. [SECURITY.md](SECURITY.md) describes safe handling of local inputs and output files.
