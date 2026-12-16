# Constrained Aerodynamic Bayesian Optimization

Use Gaussian processes for synthetic drag and lift observations. Expected improvement is weighted by the estimated probability of satisfying the lift constraint.

## Evaluation

The search reports the best observed feasible candidate across 20 initial and 40 sequential evaluations. Feasibility is based on noisy observations.

## Scope

The objective is a simple synthetic function. Results do not establish aerodynamic performance or replace CFD validation.

## Saved results

The script writes [metrics.json](metrics.json) and figures in [plots](plots/).

| Metric | Value |
|---|---|
| evaluations | 60 |
| lift_constraint_max | -0.05 |
| best_observed_feasible_Cd | 0.15146 |
| observed_Cl | -0.37829 |

[Figure 1](plots/fig1_bo_convergence.png) · [Figure 2](plots/fig2_cd_cl_tradeoff.png) · [Figure 3](plots/fig3_radar_optimal.png) · [Figure 4](plots/fig4_response_surface.png)

## Run

~~~bash
python -m pip install -r requirements.txt
python src/train_bayesopt.py
~~~

Run from the repository root. Results use fixed random seeds. Numerical results can vary across library versions.

## Notes

[Technical notes](docs/technical_notes.md) · [Interview questions](docs/qna.md)
