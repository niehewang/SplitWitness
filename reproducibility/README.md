# Reproducing recipient attribution for LoRA adapters

Given a clean adapter, a registry of personalized copies and a suspect update, the experiment asks which registered recipients contributed to the update and how many modules can be attributed to each. The training stage measures the task utility of personalized and edited copies. The measurement stage compares attribution scores on the same suspects and records the known module assignments used to construct each case.

**All published seeds and derived keys are for numerical verification only.** A real issuance requires a fresh, private, independent registration for each copy. Generate the registration once before distribution. Never copy an existing test key from a reference adapter, reuse an experimental seed for deployment or select a registration after examining the suspect. The deterministic examples here do not provide secrecy.

Run the commands below from the directory containing both `src/` and `reproducibility/`. All paths supplied to the command line may be relative to the current directory. Every output must be a **new directory with an existing parent**. An existing directory is refused even if empty. The commands do not resume an incomplete run.

## Included files

| Path | Purpose |
| --- | --- |
| `reproducibility/run.py` | Select cells, validate inputs, train and measure |
| `reproducibility/config.py` | Input fingerprints, eight training cells and fixed seeds |
| `reproducibility/assets.py` | Model revisions, byte counts, SHA-256 digests and acquisition |
| `reproducibility/test_cli.py` | Offline tests using synthetic input files and simulated training and measurement calls |
| `src/textdata.py`, `src/learn.py` | Original archive locations, conversion, sampling, adaptation and utility evaluation |
| `src/mark.py`, `src/extract.py`, `src/detector.py`, `src/envelope.py` | Issuance, interference estimation, directional evidence and count bounds |
| `src/projections.py`, `src/rivals.py`, `src/signedls.py`, `src/witness.py`, `src/forensics.py` | Comparisons, case construction and scoring |
| `src/metrics.py` | Fractional credit for ties, recipient recovery and count-bound diagnostics |
| `src/stress.py`, `src/angles.py`, `src/nullcheck.py`, `src/power.py` | Controlled angle experiment, null simulations and dense export |
| `src/mixture_utility.py` | Paired utility evaluation with a fixed background classifier |

## Installation

Use a new 64-bit Python environment. The following examples use Python 3.11. The reference training environment used Python 3.9, PyTorch 2.5.1 with CUDA 11.8, NumPy 1.26.4, SciPy 1.13.1 and Transformers 4.51.3. The text converter uses PyArrow 18.1.0 for the two Parquet datasets. The requirements file pins the direct dependencies and selected tokenizer dependencies. It does not freeze drivers or every transitive package.

**Linux with CUDA 11.8**

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r reproducibility/requirements.txt
python -m pip check
```

**Windows PowerShell with CPU wheels**

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r reproducibility/requirements.txt
& $python -m pip check
```

Both platforms can use either wheel index. Choose the matching wheel before installing the requirements. See the [PyTorch 2.5.1 installation matrix](https://pytorch.org/get-started/previous-versions/). In PowerShell, replace `python` in the following commands with `& $python` when the environment is inactive.

CUDA training uses bfloat16 backbone weights. Use a compatible NVIDIA GPU visible as device 0, with `nvidia-smi` on the executable search path and physical device 0 mapped to logical device 0. The thermal monitor queries physical device 0. It pauses at 83 °C until the reading drops to 74 °C or lower. CPU training uses float32 and can take substantially longer. The measurement stage uses NumPy and SciPy on CPU for either training device. Allow space for both downloaded archives and converted JSONL, approximately 1.64 GB of model weights, and the run outputs. The largest prefix buffer alone needs about 1.95 GiB of host memory on CPU or 0.98 GiB with CUDA, before model weights, batches, tokenizer state and scoring arrays.

## Quick check without data or models

```bash
python -B reproducibility/run.py plan
python -B reproducibility/test_cli.py -v
```

The first command lists eight cells and 64 planned measurement files. The second checks holdout construction on synthetic rows, seed rotation, input verification, rejection of reused paths and detection of a modified training artifact. It creates a temporary synthetic archive and uses test doubles for training, scoring, stress and paired utility. The actual metrics routine checks a synthetic 32-way tie. No model is loaded or downloaded. Use standard Python with assertions enabled for all commands.

## Training design

Each row in the table gives the requested sample counts before token-level duplicate removal. Cell numbers correspond to the order in `config.py`. For each pair of cells, the two backbones use the same sampling seed. Tokenizers can eliminate different rows after truncation.

| Corpus | BGE cell | Qwen cell | Train | Test | Max tokens | Sampling seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CLINC150, in scope | 1 | 5 | 6,000 | 1,800 | 40 | 5000 |
| AG News | 2 | 6 | 6,000 | 2,000 | 64 | 5001 |
| MASSIVE 1.0, en-US | 3 | 7 | 5,760 | 1,800 | 40 | 5002 |
| DBpedia-14 | 4 | 8 | 5,600 | 1,960 | 64 | 5003 |

The converter preserves the source row order. The sampler deduplicates normalized text, removes from training any text found in the official test split and samples in randomized class rounds. In AG News, 768 training indices and 256 test indices used in an earlier development split are excluded from the corresponding partitions. Input preparation reconstructs the two exclusion vectors from the local AG News partitions with NumPy seed 403. The test split is drawn first. Each ordered vector is checked using the SHA-256 of its little-endian int32 bytes, independently of ZIP metadata. The repository contains neither vector. If the provider changes the partition order or text, obtain the matching archive. Do not substitute another exclusion set. After truncation, the first test occurrence takes precedence over duplicate training inputs. The effective counts are available in each new `split.npz`.

Four seeds per cell give 32 fitted adapters in the full plan. Every fit uses rank 8 in four modules of each of the final four blocks for four epochs. BGE uses the query, value, attention output and feed-forward output projections. Qwen uses the query, key, value and output projections. The frozen prefix is cached in memory for one cell. The tasks include evaluation at relative strengths 0.03 and 0.10 and a continuation step for the stronger mark.

## Acquire and run

Only `fetch` requests data from external sites. Check the data and model terms below before using it. Select a single cell for a smaller run. Repeat `--cell` to select several. Omitting it selects the full plan. A single cell still performs four complete training fits.

```bash
python -B reproducibility/run.py fetch --cell 1 --out inputs-small
python -B reproducibility/run.py verify --cell 1 --inputs inputs-small
python -B reproducibility/run.py run --cell 1 --inputs inputs-small --device cpu --out trial-small
```

To reproduce all eight cells and run measurement separately, use the following commands. Training verifies all selected input bytes before loading a model. Measurement verifies the training plan, source snapshot and every declared training artifact. It requires only the completed training directory and the same source files.

```bash
python -B reproducibility/run.py fetch --out inputs-full
python -B reproducibility/run.py verify --inputs inputs-full
python -B reproducibility/run.py train --inputs inputs-full --device cuda --out fits-full
python -B reproducibility/run.py measure --training fits-full --out scores-full
```

The equivalent combined command is `python -B reproducibility/run.py run --inputs inputs-full --device cuda --out trial-full`. The two stages write `trial-full/training/` and `trial-full/measures/`. If measurement fails after successful training, use `measure --training trial-full/training --out scores-retry` with a fresh destination. A completed stage has a `complete.json` file. Training and measurement records contain digests of their outputs and the software used. Moving a complete training directory is supported. Changing the source files, including line endings, invalidates the recorded source digests.

### Case metrics, stress tests and paired utility

The next commands use the separate training and measurement directories above. Each stage uses every cell from its input record. On Windows, place the training and stress or utility output directories on the same drive so the recorded directory reference is relative. The stress and utility stages verify the model and corpus files again. The utility stage inherits the training device.

```bash
python -B reproducibility/run.py metrics --measures scores-full --out metrics-full
python -B reproducibility/run.py stress --inputs inputs-full --training fits-full --out stress-full
python -B reproducibility/run.py utility --inputs inputs-full --training fits-full --out utility-full
```

To execute all five stages in order from the prepared inputs in a **single new run**, use

```bash
python -B reproducibility/run.py run --extended --inputs inputs-full --device cuda --out full-replay
```

This writes `training/`, `measures/`, `metrics/`, `stress/` and `utility/`. Omitting `--extended` runs only the first two stages. To limit the run, add one or more `--cell` selections. The controlled angle grid is fixed even in a single-cell stress run.

### Offline staging

The model downloader requests each recorded ModelScope revision first. If that endpoint is unavailable, it accepts current content only when the full file length and digest match. Text archive URLs and required digests are in `src/textdata.py` under `SOURCES`. To work without network access, prepare a separate directory called `archives` with the original files in this layout. For a subset, include only the relevant models and datasets.

```text
archives/
  models/
    bge-small-en-v1.5/   files listed for BGE in config.py
    Qwen3-0.6B/          files listed for Qwen in config.py
  text/source/
    clinc150-full.json
    agnews-train.parquet
    agnews-test.parquet
    massive-1.0.tar.gz
    dbpedia-train.parquet
    dbpedia-test.parquet
```

```bash
python -B reproducibility/run.py fetch --source archives --out inputs-offline
python -B reproducibility/run.py verify --inputs inputs-offline
```

The offline command copies only named files into a fresh tree, rebuilds the normalized splits and verifies their digests. It never falls back to a network request. If a provider changes a file, obtain the archived bytes identified by the recorded digest. Do not substitute another split or tokenizer under the same name.

## Reading the output

Each training cell writes `split.npz`, one set of `weights_*, tuned_*, logits_*` NPZ files per seed and a `model_<seed>.json` record with accuracy and prefix agreement. `return.json` groups utility results by cell in seed order. All weights, indices, labels and logits are computed locally.

Each measurement uses the next two seeds in the same four-seed cycle as the first and second background. A gallery contains 32 recipients. The measurement files are named `<seed>_10.npz` and `<seed>_3.npz`. They contain 47 and 8 cases, respectively. `names` labels the case axis, `streams` records shuffled recipient order, and `mask` gives the case-by-recipient-by-module reference assignments. `p` stores adjusted module evidence. `L` stores lower counts. `rank_*` arrays contain scores for ranking candidates. They are not calibrated probabilities. The seeds and their derived cases share training data and backgrounds. The number of case vectors is not the number of independent fitted models.

To inspect a local example after the small run, use

```bash
python -c "import numpy as np; x=np.load('trial-small/measures/12001_10.npz',allow_pickle=False); print(x['names'], x['mask'].shape, x['L'].shape)"
```

Expect `mask` to have shape `(47, 32, 16)` and `L` to have shape `(47, 32)`. Keep exact ties when evaluating rankings. The depth profile and complete left subspace can coincide for equal-energy marks issued from the same anchor. Truncating the reference directions can break this equality.

The extended stages retain the individual observations.

- `metrics` writes one NPZ with the same filename as each measurement file. The `rank_*` fields here give the fraction of top-tied candidates who are known contributors, with absolute and relative tolerance $10^{-10}$. Other fields include any and complete contributor recovery, false attribution, overcount and the null-subset diagnostic. The evaluation keeps calibration separate from ranking.
- `stress` writes `angles.npz` for a 31 by 31 angle and noise grid using 128 keys. It also creates `power.npz` with single-cap detection probabilities and quadrature checks. It writes `blank_<seed>.npz` for the two background null controls and `export_<seed>.npz` for dense export on the first seed in each cell. Dense export simulates a bfloat16 base even when training uses CPU float32.
- `utility` writes `<seed>.npz` with `names`, `test`, `label`, `logits`, `accuracy`, `gain`, `support`, `ranks` and timing fields. All 11 conditions use the next seed's classifier. The clean background comes first. Five marked mixtures use `f8_100`, `support_4`, `r8_100`, `f8_250` and `r8_250`. Their five `plain_` controls use the same background, module support, mixing weights and recoding with the unmarked target. `gain` is `accuracy[1:6] - accuracy[6:11]`. Multiply by 100 for percentage points. Test order is preserved. Recomputing the frozen prefix only on test rows can change batch boundaries.

## Scope, attribution and rights

This package covers training, case-level measurement, diagnostic simulations and paired utility. It does not establish a legal ownership claim. It assumes access to aligned updates. Some comparisons also use the clean adapter. CPU and CUDA arithmetic, software versions, thread counts and near-tied singular directions can affect numerical results. The tests check orchestration. They do not certify bitwise agreement of independent training runs.

No corpus, pretrained model or trained adapter is bundled here. Access and reuse remain subject to the source terms. No software license is granted by this README. For academic use, cite the associated study and credit the providers and original works below.

| Resource | Source and credit |
| --- | --- |
| CLINC150 | [Larson et al.](https://doi.org/10.18653/v1/D19-1131), [data and CC BY 3.0 terms](https://github.com/clinc/oos-eval/blob/master/LICENSE) |
| MASSIVE | [FitzGerald et al.](https://doi.org/10.18653/v1/2023.acl-long.235), [Amazon MASSIVE](https://github.com/alexa/massive), CC BY 4.0 in the 1.0 archive |
| AG News | Antonio Gulli and [Zhang et al.](https://papers.nips.cc/paper/2015/file/250cf8b51c773f3f8dc8b4be867a9a02-Paper.pdf), [fixed dataset card](https://huggingface.co/datasets/fancyzhx/ag_news/blob/eb185aade064a813bc0b7f42de02595523103ca4/README.md). The card describes academic research use and lists the license as unknown. Do not infer redistribution rights. |
| DBpedia-14 | DBpedia and [Zhang et al.](https://papers.nips.cc/paper/2015/file/250cf8b51c773f3f8dc8b4be867a9a02-Paper.pdf), [fixed dataset card with CC BY-SA 3.0 and GFDL information](https://huggingface.co/datasets/fancyzhx/dbpedia_14/blob/9abd46cf7fc8b4c64290f26993c540b92aa145ac/README.md) |
| BGE | [BAAI model card](https://huggingface.co/BAAI/bge-small-en-v1.5), [ModelScope files](https://www.modelscope.cn/models/BAAI/bge-small-en-v1.5) |
| Qwen | [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B), [ModelScope files](https://www.modelscope.cn/models/Qwen/Qwen3-0.6B) |

## Additional analysis on new keys

After the full replay with the original four corpora, run the following separately.

```sh
python -B reproducibility/run.py refine --inputs inputs-full --training full-replay/training --out new-keys
```

This secondary experiment uses three fresh galleries per trained anchor. Files named by anchor seed and repeat contain 15 conditions each. The nine rows of L follow three threshold families (balanced, front-loaded, individual Bonferroni), each in the same order of tests (eight caps, distinct active caps, active plus a ridge direction). The nine methods are separate procedures. The maximum over procedures is not a valid report. The seed settings are for reproduction only.
