# PARCO for MAST

Standalone implementation of **PARCO** (constrained temporal counterfactual search and evaluation) on the public **MAST** dataset ([TokaMark](https://github.com/ukaea/TokaMark) task `2-1`, resampled to 200 Hz).

- **State channels (`29`)**: 10 `pf_active-coil_current`, 1 `pf_active-solenoid_current`, 1 `summary-ip`, and 17 `equilibrium` geometry/MHD scalars.
- **Conditioning channels (`5`)**: 4 `pf_active-coil_voltage` (optimized via 5 piecewise-linear temporal knots over a 10-sample / 50 ms horizon) + 1 `summary-power_nbi` (held fixed at factual values).

## Structure

```text
parco_mast/
├── configs/
│   ├── mast_silver_label_rules.yaml      # Operator-log silver-label rules
│   └── mast_normal_cohort_rules.yaml     # Conservative normal-cohort eligibility rules
├── src/parco_mast/
│   ├── channels.py                       # 29 state + 5 actuator channel definitions
│   ├── data.py                           # Zarr 200 Hz loader, window builders, RobustNormalizer
│   ├── labels.py                         # Three-state silver labels & conservative normal cohort
│   ├── models.py                         # TrajectoryAutoencoder & causal DynamicsForecaster
│   ├── training.py                       # Reproducible float32 training loops
│   ├── evaluator.py                      # k-NN ReferenceBank, calibration, causal trigger confirmation
│   ├── constraints.py                    # Empirical voltage bounds/slew & Dykstra feasibility repair
│   └── counterfactual.py                 # Knot interpolation, PARCO objective, Random / Adam / CEM solvers
├── scripts/
│   ├── prepare_cohorts.py                # Build silver-label manifest and normal cohort CSVs
│   ├── train_evaluator.py                # Train normal-manifold autoencoder & reference bank
│   ├── train_dynamics.py                 # Train causal dynamics forecaster & control-dependence metrics
│   ├── evaluate_confirmation.py          # Shot-disjoint 400-shot confirmation & 3-way silver stratification
│   └── run_parco_benchmark.py            # Validation causal trigger calibration & held-out PARCO benchmark
└── tests/
    └── test_parco_mast.py                # Unit and synthetic end-to-end tests
```

## Installation

```bash
pip install -e .
```

## Usage

Point `TOKAMARK_ROOT` (or `--tokamark-dir`) to the local TokaMark v1 directory:

```bash
export TOKAMARK_ROOT=/path/to/tokamark

python scripts/prepare_cohorts.py --exp-dir outputs/mast_parco
python scripts/train_evaluator.py --exp-dir outputs/mast_parco
python scripts/train_dynamics.py --exp-dir outputs/mast_parco
python scripts/evaluate_confirmation.py --exp-dir outputs/mast_parco
python scripts/run_parco_benchmark.py --exp-dir outputs/mast_parco
```

## Tests

```bash
pytest
```
