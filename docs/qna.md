# Constrained Aerodynamic Bayesian Optimization — Interview questions

## What does the implementation do?

Use Gaussian processes for synthetic drag and lift observations. Expected improvement is weighted by the estimated probability of satisfying the lift constraint.

## How are results evaluated?

The search reports the best observed feasible candidate across 20 initial and 40 sequential evaluations. Feasibility is based on noisy observations.

## What limits the conclusions?

The objective is a simple synthetic function. Results do not establish aerodynamic performance or replace CFD validation.
