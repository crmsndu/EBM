# Repository Guidelines

## Project Structure & Module Organization

This repository is a collection of related research codebases rather than a single package.

- `EqM/`: Equilibrium Matching image-generation project. Main entry points are `train.py`, `sample_gd.py`, `sample.py`, and `models.py`.
- `diffusion-ccsp/`: diffusion and EBM-based continuous constraint solving. Core files include `train_ddpm.py`, `solve_csp.py`, `train_utils.py`, `datasets.py`, `networks/`, and `envs/`.
- `ebm-cmp/` and `ebm-imp/`: smaller EBM experiment and profiling folders.
- Large assets, renders, and generated outputs live under project-specific folders such as `diffusion-ccsp/renders/` and `EqM/samples/`.

There is no unified `src/` or `tests/` directory. Treat each subproject as independently runnable.

## Build, Test, and Development Commands

Use `uv` for local environment and package management. Keep the existing dependency files, but prefer `uv venv` and `uv pip`.

- `cd EqM && uv venv && source .venv/bin/activate && uv pip install -r requirements.txt`
  Creates a local EqM virtualenv and installs Python dependencies.
- `cd EqM && uv pip install torch torchvision`
  Installs core PyTorch packages when they are not already present in the environment.
- `cd EqM && torchrun --nnodes=1 --nproc_per_node=1 train.py --model EqM-XL/2 --data-path /path/to/data`
  Runs EqM training on one GPU.
- `cd EqM && torchrun --nnodes=1 --nproc_per_node=1 sample_gd.py --model EqM-XL/2 --ckpt /path/to/model.pt`
  Runs EqM sampling.
- `cd diffusion-ccsp && uv venv && source .venv/bin/activate && uv pip install -r requirements.txt`
  Creates and installs the CCSP environment.
- `cd diffusion-ccsp && python train_ddpm.py`
  Starts CCSP training with the default qualitative setup.
- `cd diffusion-ccsp && python solve_csp.py`
  Runs CCSP evaluation / solving.

## Coding Style & Naming Conventions

- Python is the primary language; use 4-space indentation and keep new code ASCII unless the file already uses Unicode.
- Match existing naming styles: `snake_case` for functions and variables, `PascalCase` for classes, and descriptive script names such as `train_ddpm.py` or `sample_gd.py`.
- Prefer small, local edits that preserve existing research code structure. Avoid repo-wide refactors unless requested.
- No formatter or linter config is checked in; follow the surrounding file style.

## Testing Guidelines

- There is no centralized automated test suite.
- Validate changes by running the smallest relevant command for the affected subproject.
- For performance work, record exact command lines, hardware, checkpoint paths, and seeds.
- When adding experiments, prefer reproducible scripts similar to `EqM/run_cross_step_sweep.sh`.

## Commit & Pull Request Guidelines

- Existing history uses short commit titles (for example, `EqM`, `quantization`). Prefer short, imperative summaries with scope, such as `EqM: add step timing for cross-step benchmark`.
- Keep commits focused on one subproject when possible.
- Pull requests should include:
  - the motivation and affected subproject
  - exact reproduction commands
  - expected outputs or metrics
  - screenshots or plots when the change affects profiling, generated images, or rendered scenes

## Configuration Tips

- Many workflows assume CUDA and local checkpoints.
- Prefer project-local virtualenvs such as `EqM/.venv` and `diffusion-ccsp/.venv`.
- If CUDA-specific PyTorch wheels are needed, install them explicitly with `uv pip` against the correct index before running training or sampling.
- `diffusion-ccsp` also expects `Jacinle` on `PYTHONPATH`; see `diffusion-ccsp/setup.sh`.
- Do not commit generated samples, large checkpoints, or profiler traces unless explicitly needed.
