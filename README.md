# cl

Research code for continual-learning experiments built on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory).

## Layout

- `src/llamafactory/train/cl/`: continual-learning trainer, collator, metrics and workflow patches.
- `config/`: training/evaluation shell scripts (`train*.sh`, `run*.sh`, `eval*.sh`).
- `patch/`: model/trainer patches.
- `scripts/`: utilities for data preparation and evaluation.
- `docker/`: container recipes.

## Usage

Install the package from the repository root, then run a training recipe, for example:

```bash
pip install -e ".[torch,metrics]"
bash config/train.sh <num_gpus> <gpus> llama3-8b order_1 lora 1 1e-4 8 fewshot -1
```

Set `WANDB_API_KEY` in the environment if Weights & Biases logging is enabled. Benchmark datasets and development tests are not tracked in this repository; prepare datasets from the official benchmark sources.
