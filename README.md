# DTFJSS for Flexible Job-Shop Scheduling

This repository contains the implementation of a digital twin-driven flexible job-shop scheduling framework (DTFJSS).

## Installation

Use Python 3.10 or later with a CUDA-enabled PyTorch environment for the default configuration. Install the dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

## Repository Structure

| Path | Purpose |
| --- | --- |
| `configs/` | Training and dynamic experiment configurations. |
| `data/` | Directory for user-supplied static and dynamic benchmark instances. |
| `dfag_rl/` | DFAG-RL and DT-DIAR implementations. |
| `dtfjss/` | Dynamic scenario generation and evaluation. |
| `scripts/` | Static evaluation. |
| `.gitignore` | Git ignore rules. |
| `LICENSE` | MIT License. |
| `README.md` | Project documentation. |
| `requirements.txt` | Python dependencies. |

## Usage

Run all commands from the repository root.

### Step 1. Check the Environment

```sh
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### Step 2. Training

```sh
python -m dfag_rl.train --config configs/train.yaml
```

Use the `best.pt` checkpoint from the desired training run. The first run saves it to `runs/dfag_rl/best.pt`.

### Step 3. Static Evaluation

Place your `.fjs` benchmark instances in `data/instances/` or its subdirectories.

```sh
python scripts/evaluate.py --checkpoint runs/dfag_rl/best.pt --data data/instances
```

### Step 4. Dynamic Scenario Generation

Place your `.fjs` instances in `data/dynamic/instances/` and set the checkpoint path in `configs/dynamic.json`.

```sh
python -m dtfjss.build_scenarios --config configs/dynamic.json
```

### Step 5. Dynamic Rescheduling and Evaluation

```sh
python -m dtfjss.run_experiment --config configs/dynamic.json
```

Results are saved in `results/dynamic/`.

## License

This project is licensed under the [MIT License](LICENSE).
