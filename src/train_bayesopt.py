"""Constrained Bayesian search on a synthetic aerodynamic objective."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)
rng = np.random.default_rng(777)
names = ["hood_angle", "windshield_a", "rear_angle", "roof_camber", "diffuser_angle"]
bounds = np.array([(8, 18), (25, 38), (5, 30), (.02, .12), (5, 15)], dtype=float)
lo, hi = bounds.T
limit = -0.05


def drag_mean(x):
    h, w, r, c, d = x
    return .275 + .008*(w-30) + .005*(r-15) - .25*c - .003*(d-10) + .0015*h


def lift_mean(x):
    h, w, r, c, d = x
    return -.05 + .004*(w-30) - .3*c - .018*d


def observe(x):
    return drag_mean(x) + rng.normal(0, .002), lift_mean(x) + rng.normal(0, .002)


def latin_hypercube(n):
    z = np.column_stack([(rng.permutation(n) + rng.random(n))/n for _ in names])
    return lo + z*(hi-lo)


def fit_gp(z, y):
    kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(len(names)), nu=2.5)
    alpha = (.002/max(float(np.std(y)), 1e-6))**2
    return GaussianProcessRegressor(kernel=kernel, alpha=alpha, normalize_y=True,
                                    random_state=777).fit(z, y)


def main():
    x = latin_hypercube(20)
    cd, cl = np.array([observe(row) for row in x]).T
    for _ in range(40):
        z = (x-lo)/(hi-lo)
        gp_cd, gp_cl = fit_gp(z, cd), fit_gp(z, cl)
        feasible = cl <= limit
        incumbent = float(cd[feasible].min()) if feasible.any() else None

        def acquisition(point):
            mu_c, sd_c = gp_cl.predict(point[None, :], return_std=True)
            probability = norm.cdf((limit-mu_c[0])/max(sd_c[0], 1e-9))
            if incumbent is None:
                return -probability
            mu, sd = gp_cd.predict(point[None, :], return_std=True)
            sd = max(sd[0], 1e-9)
            improvement = incumbent - mu[0]
            t = improvement/sd
            ei = improvement*norm.cdf(t) + sd*norm.pdf(t)
            return -ei * probability

        candidates = [minimize(acquisition, rng.random(len(names)), method="L-BFGS-B",
                               bounds=[(0, 1)]*len(names)) for _ in range(12)]
        candidate = min(candidates, key=lambda result: result.fun).x
        next_x = lo + candidate*(hi-lo)
        next_cd, next_cl = observe(next_x)
        x = np.vstack([x, next_x]); cd = np.append(cd, next_cd); cl = np.append(cl, next_cl)

    feasible_idx = np.flatnonzero(cl <= limit)
    if not len(feasible_idx):
        raise RuntimeError("No observed candidate satisfied the lift constraint")
    best = feasible_idx[np.argmin(cd[feasible_idx])]
    design = x[best]
    metrics = {"evaluations": len(x), "lift_constraint_max": limit,
               "best_observed_feasible_Cd": round(float(cd[best]), 5),
               "observed_Cl": round(float(cl[best]), 5),
               "design": dict(zip(names, map(lambda v: round(float(v), 4), design)))}
    (ROOT/"metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    best_history = np.minimum.accumulate(np.where(cl <= limit, cd, np.inf))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.where(np.isfinite(best_history), best_history, np.nan))
    ax.axvline(19, color="grey", linestyle=":", label="End of initial design")
    ax.set(xlabel="Evaluation", ylabel="Best observed feasible Cd", title="Constrained search")
    ax.legend(); fig.tight_layout(); fig.savefig(PLOTS/"fig1_bo_convergence.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(cd[cl <= limit], cl[cl <= limit], label="Feasible")
    ax.scatter(cd[cl > limit], cl[cl > limit], label="Infeasible")
    ax.scatter([cd[best]], [cl[best]], marker="*", s=140, label="Best observed feasible")
    ax.axhline(limit, color="grey", linestyle=":")
    ax.set(xlabel="Observed Cd", ylabel="Observed Cl", title="Synthetic evaluations")
    ax.legend(); fig.tight_layout(); fig.savefig(PLOTS/"fig2_cd_cl_tradeoff.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, (design-lo)/(hi-lo)); ax.tick_params(axis="x", labelrotation=25)
    ax.set(ylabel="Fraction of allowed range", title="Best observed feasible design", ylim=(0, 1))
    fig.tight_layout(); fig.savefig(PLOTS/"fig3_radar_optimal.png", dpi=150); plt.close(fig)
    w, r = np.meshgrid(np.linspace(lo[1], hi[1], 40), np.linspace(lo[2], hi[2], 40))
    surface = np.array([[drag_mean([design[0], a, b, design[3], design[4]])
                         for a,b in zip(wr, rr)] for wr,rr in zip(w,r)])
    fig, ax = plt.subplots(figsize=(8, 5))
    plot = ax.contourf(w, r, surface, levels=20, cmap="RdYlGn_r")
    fig.colorbar(plot, ax=ax, label="Mean synthetic Cd")
    ax.scatter([design[1]], [design[2]], color="white", marker="*")
    ax.set(xlabel="Windshield angle (°)", ylabel="Rear angle (°)", title="Synthetic response slice")
    fig.tight_layout(); fig.savefig(PLOTS/"fig4_response_surface.png", dpi=150); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
