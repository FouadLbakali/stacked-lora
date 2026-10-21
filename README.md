# Stacked LoRA

Subject-adaptive fine-tuning of EEG foundation models (REVE, LaBraM, LUNA) for motor-imagery decoding.

[![arXiv](https://img.shields.io/badge/arXiv-2607.03094-b31b1b.svg)](https://arxiv.org/abs/2607.03094)
[![Python ≥ 3.11](https://img.shields.io/badge/python-%E2%89%A5%203.11-blue.svg)](https://www.python.org/)

<p align="center">
  <img src="assets/method.jpg" alt="Stacked LoRA: frozen backbone with a shared global LoRA adapter and per-subject LoRA adapters" width="560">
</p>

Each targeted linear layer of a frozen backbone gets a **global** LoRA adapter
shared by all subjects plus a **subject-specific** adapter routed per sample;
both are trained jointly with a shared head, and can be merged into one model
per subject after training.

<p align="center">
  <img src="assets/bciciv2a_subjects_bars.png" alt="Per-subject and overall test accuracy on BCIC IV-2a with REVE" width="820">
</p>

## Usage

```bash
uv sync
uv run stacked-lora --model reve --mode stacked --dataset bciciv2a --seed 42
```

- `--model` `reve` | `labram` | `luna`
- `--mode` `linear` | `global` | `subject-specific` | `stacked`
- `--dataset` `bciciv2a` | `physionet` | `zuo2025`

Backbones are downloaded from the Hugging Face Hub and datasets via
[MOABB](https://moabb.neurotechx.com/). See `uv run stacked-lora --help` for all options.

To reproduce the paper (results in `results/new_<model>/`):

```bash
uv run python scripts/run_all.py
uv run python scripts/plot_subjects_bciciv2a.py
```

## Citation

```bibtex
@misc{sarhane2026stackedlora,
  title         = {Stacked LoRA for Subject-Adaptive EEG Foundation Models in Motor Imagery Decoding},
  author        = {Sarhane, Aymen and Lbakali, Fouad and Souissi, Mouad and Lys, Jonathan and Lioi, Giulia},
  year          = {2026},
  eprint        = {2607.03094},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2607.03094}
}
```

Built on [REVE](https://huggingface.co/brain-bzh/reve-base),
[LaBraM](https://github.com/935963004/LaBraM) (via
[braindecode](https://github.com/braindecode/braindecode)),
[LUNA](https://github.com/pulp-bio/BioFoundation) and
[MOABB](https://github.com/NeuroTechX/moabb).
