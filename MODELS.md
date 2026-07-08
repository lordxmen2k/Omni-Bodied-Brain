# Models & Large Files

This repo's source code is fully self-contained for `pip install` + `python -m
pytest`, but several **large model weight files are excluded from git** because
they'd blow past GitHub's 100 MB/file limit. This document lists what those
files are, where they live locally, and where to get them.

## Excluded by `.gitignore`

| Pattern | What's excluded | Size range |
|---|---|---|
| `checkpoints/` | All PyTorch training checkpoints | 5 MB – 500 MB |
| `*.pt`, `*.pth`, `*.ckpt` | Torch save files | " |
| `*.safetensors`, `*.bin` | HuggingFace / transformers weights | 100 MB – 10 GB |
| `*.onnx`, `*.gguf`, `*.h5`, `*.hdf5`, `*.tflite` | Exported / quantized models | varies |
| `logs/` | Dashboard + training logs | grows over time |
| `*.log` | Ad-hoc debug logs | — |
| `data_cache/`, `*.parquet`, `*.arrow` | Datasets | 100 MB – 50 GB |
| `hf_cache/`, `~/.cache/huggingface/` | Auto-downloaded model weights | 1 GB – 30 GB |
| `wandb/` | WandB run metadata | grows |
| `playwright-browsers/`, `ms-playwright/` | Browser binaries (~500 MB each) | — |

## Where to get the specific files referenced by this repo

### Franka dashboard BC checkpoint

The dashboard's `LowLevelController` is loaded from
`checkpoints/low_level_bc_franka_real_v3.pt` at server startup. The path is
hard-coded in `omnibrain/dashboard/app.py`:

```python
CKPT_PATH = "checkpoints/low_level_bc_franka_real_v3.pt"
```

**If the checkpoint is missing, the dashboard still runs** — the IK controller
operates entirely on its own. The checkpoint is only the "residual BC baseline"
loaded for honest framing. To regenerate locally:

```bash
cd omnibrain
$env:PYTHONPATH = "."
python -m omnibrain.low_level.train_eval_franka_real_v3 --steps 5000
# Writes checkpoints/low_level_bc_franka_real_v3.pt
```

To reproduce the published v3 result (~26.7% BC success on 5k demos):
- The training script logs the run to `logs/franka_v3_retrain.log`.
- The dashboard picks up the file by name; no code change required.

### Phase 1 / Phase 2 model checkpoints (referenced in README)

These are produced by the training entry points in `omnibrain/high_level/` and
`omnibrain/low_level/`. They are not checked in by design:

```bash
# High-level VLM + decoder head
python -m omnibrain.high_level.train_high_level --steps 200
# Writes checkpoints/high_level_bc_v*.pt

# Low-level MLP controller
python -m omnibrain.low_level.train_bc --steps 300 --body franka
# Writes checkpoints/low_level_bc_*.pt

# SAC fine-tune
python -m omnibrain.low_level.train_sac --steps 200
# Writes checkpoints/sac_*.pt
```

### HuggingFace / VLM backbones

`omnibrain/high_level/vlm.py` supports `Qwen2VLBackbone()` which expects a
HuggingFace model id (e.g. `Qwen/Qwen2-VL-2B-Instruct`). The first run
auto-downloads weights into `~/.cache/huggingface/` (~4 GB). This directory is
git-ignored.

To pre-download:

```bash
pip install transformers accelerate
python -c "from transformers import Qwen2VLForConditionalGeneration; Qwen2VLForConditionalGeneration.from_pretrained('Qwen/Qwen2-VL-2B-Instruct')"
```

## Sanity check after clone

After cloning fresh, the repo should be small (~10 MB source) and pass tests
without needing any of the above downloads:

```bash
git clone https://github.com/lordxmen2k/Omni-Bodied-Brain
cd Omni-Bodied-Brain
pip install -r requirements.txt
$env:PYTHONPATH = "."
python -m pytest tests/ -v
```

Then optionally run training to regenerate the checkpoints locally. Or skip
them and use the dashboards (which fall back to closed-loop IK if the BC
checkpoint is missing).