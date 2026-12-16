# Constrained Aerodynamic Bayesian Optimization — Technical notes

## Method

Use Gaussian processes for synthetic drag and lift observations. Expected improvement is weighted by the estimated probability of satisfying the lift constraint.

## Evaluation

The search reports the best observed feasible candidate across 20 initial and 40 sequential evaluations. Feasibility is based on noisy observations.

## Limitations

The objective is a simple synthetic function. Results do not establish aerodynamic performance or replace CFD validation.
