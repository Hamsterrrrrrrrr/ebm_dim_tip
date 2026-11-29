# Arctic Sea Ice Tipping Behavior under Solar Dimming in a Two-Layer Energy Balance Model

This repository contains the code for the paper:

> Wang, Y., & Visioni, D. *Arctic Sea Ice Tipping Behavior under Solar Dimming in a Two-Layer Energy Balance Model.* (in preparation)

## Code structure

**Model core**
- `params.py` – model parameters, regimes and experiment cases
- `grid.py` – latitude grid
- `physics.py` – two-layer energy balance model physics
- `stepper.py` – time integration and initial state
- `ramp.py` – forcing / solar dimming ramps for hysteresis experiments, ice-edge diagnostics
- `thresholds.py` – tipping thresholds and hysteresis loop width
- `diagnostics.py` – diagnostic quantities
- `store.py` – saving and loading model runs

**Experiments** (`run_*.py`)
- `run_cases.py`, `run_cases_profiles.py` – baseline cases
- `run_ghg.py` – greenhouse gas forcing
- `run_srm.py`, `run_srm_wide.py` – solar dimming (SRM) experiments
- `run_dimming_response.py` – response to solar dimming
- `run_delay.py` – delayed SRM deployment
- `run_window.py` – deployment window experiments
- `run_phase_sweep.py` – phase sweep
- `run_diffusion_sweep.py` – diffusion sensitivity
- `run_convergence.py` – numerical convergence test
- `run_snapshots_*.py` – snapshot diagnostics (budget, mechanism, seasonal, SRM)

## Requirements

Python 3 with `numpy` and `scipy`.

## Usage

Run any experiment script from the repository root, e.g.

```bash
python run_srm.py
```

Results are saved via `store.py`.

## Citation

If you use this code, please cite the paper above and the archived code:
DOI: (to be added after Zenodo release)

## License

MIT License – see `LICENSE`.
