---
name: notebook-uv-workflow
description: >-
  Manage Python dependencies, scripts, and Jupyter notebook execution using uv
  in bike-sharing-ml. Use this skill when running Python scripts, executing
  notebooks end-to-end, or verifying reproducible outputs.
---

# Notebook & `uv` Workflow

Follow this procedure to keep execution reproducible with `uv` and Jupyter.

## Steps

1. **Sync Environment**
   - Ensure the virtual environment matches `pyproject.toml` and `uv.lock`:
     ```bash
     uv sync
     ```
   - Add new packages only when needed via `uv add <package>`.

2. **Run Python Scripts**
   - Always invoke Python through `uv run`:
     ```bash
     uv run python path/to/script.py
     ```

3. **Execute Notebooks Reproducibly**
   - Execute a notebook cleanly top-to-bottom in a fresh kernel using `nbconvert` via `uv run`:
     ```bash
     uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_bike_sharing_demand_prediction.ipynb
     ```
   - Ensure all cells run sequentially from cell 1 without out-of-order state or manual edits to outputs.

4. **Check Code Style & Hygiene**
   - Keep `src/` and notebook code clean, readable, and deterministic (set `random_state` where applicable).
   - Do not commit large temporary artifacts or unexecuted/broken notebooks.

## Validation

- Confirm `uv run jupyter nbconvert --to notebook --execute --inplace <notebook>` exits with code `0`.
- Verify expected outputs in `results/figures/` and `results/metrics/` are regenerated cleanly after execution.
