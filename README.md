# Exploring Quantization in Generative Models

**Student:** Sachidanand VS
**NetID:** sv69

This folder contains the code for the project. To reproduce all results
(FP baseline, QAT int8/int4 fine-tunes, evaluation, and plots), run the below command:

```bash
bash run_all.sh
```

## Files overview

| File | Purpose |
|---|---|
| `run_all.sh` | One-shot orchestrator: runs all phases end to end. |
| `data.py` | Downloads TinyShakespeare, builds char vocab, writes train/val bins. |
| `model.py` | Vendored nanoGPT decoder-only Transformer (~10.6 M params). |
| `train_fp.py` | Phase 1 — FP (bf16) baseline training, saves `ckpt_fp.pt`. |
| `train_qat.py` | Phase 2 — QAT fine-tune (`--scheme int8` or `int4`). |
| `eval.py` | Phase 3 — converts and evaluates all 5 models, writes `metrics.json`. |
| `plot.py` | Generates all figures into `runs/plots/`. |

