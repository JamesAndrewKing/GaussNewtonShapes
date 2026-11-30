"""
Statistics over repeated seeds of the runs in <task>/main (no training), e.g.

    python -m experiments.seeds --tasks catenoid enneper cone rockerarm bunny jeb

Writes per task to paper_figures/<task>_chamfer_seeds.png (the JEB, without a ground truth: <task>_loss_seeds.png) the
curves of the optimizers of the paper figures (task.figure_opts): each seed's curve as the median in time bins of ~3 s;
the median over the seeds that reach the target surface (line), their range (band), and the other seeds (dashed).
On the minimal and developable surfaces (exact ground truth), each run is classified by outcome() into reaching the
target surface, an alternative solution of the loss, or a failure. The other tasks have no such classification.
The tables over seeds are made by experiments.tables.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from experiments.run import RESULTS_DIR
from experiments.tasks import TASKS
from experiments.plot import LABELS, COLORS, load_runs
from experiments.figures import PAPER_FIGURES_DIR

FAIL_CD = 1e-2
SEEDS = {"jeb": [0, 1, 2]}  ## default: 0-4


def load_seeds(task_name):
    """{opt: [(log, evals), ...]} over the seeds of the task, for the optimizers that have runs."""
    exp_dir = os.path.join(RESULTS_DIR, task_name, "main")
    runs = {}
    for opt in LABELS:
        seed_runs = [load_runs(exp_dir, [opt], s).get(opt) for s in SEEDS.get(task_name, range(5))]
        if any(seed_runs):
            runs[opt] = [r for r in seed_runs if r is not None]
    return runs


def outcome(task_name, evals):
    """
    Minimal and developable surfaces: "target" if the best model is close to the true surface; otherwise "alternative"
    if it still contains the boundary curve (another solution of the same loss, e.g. the planes through the catenoid's
    rings), else "failed" (e.g. a collapsed f whose zero set misses the boundary). Other tasks: always "target".
    """
    m = evals["best"]
    if not hasattr(TASKS[task_name], "curvature") or m["cd"] <= FAIL_CD:
        return "target"
    return "alternative" if m["interface_rms"] <= FAIL_CD else "failed"


def binned(t, v, edges):
    """
    Median of log10(v) in each time bin (the loss is logged at every iteration and oscillates, so single samples are
    noise); empty bins are interpolated, and bins after the last finite value are NaN (diverged runs).
    """
    t, v = np.asarray(t, dtype=float), np.asarray(v, dtype=float)
    ok = np.isfinite(v) & (v > 0)
    centers = (edges[:-1] + edges[1:]) / 2
    if not ok.any():
        return np.full_like(centers, np.nan)
    t, y = t[ok], np.log10(v[ok])
    idx = np.digitize(t, edges) - 1
    med = np.array([np.median(y[idx == b]) if (idx == b).any() else np.nan for b in range(len(centers))])
    has = np.isfinite(med)
    med = np.interp(centers, centers[has], med[has])
    med[centers > t[-1]] = np.nan
    return med


def plot_seeds_over_time(task_name, runs, key, ylabel, paths, opts, n_bins=400):
    budget = max(log["time"][-1] for seed_runs in runs.values() for log, _ in seed_runs)
    edges = np.linspace(0, budget, n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(1, 1, figsize=(5, 3))
    for opt in opts:
        curves, ok = [], []
        for log, evals in runs[opt]:
            t, v = (log["time"], log["loss"]) if key == "loss" else zip(*[(e["time"], e[key]) for e in evals["over_time"]])
            curves.append(binned(t, v, edges))
            ok.append(outcome(task_name, evals) == "target")
            if not ok[-1]:
                ax.plot(centers, 10 ** curves[-1], c=COLORS[opt], lw=0.6, ls="--", alpha=0.6)
        good = np.array(curves)[ok]
        if len(good):
            ax.fill_between(centers, 10 ** np.nanmin(good, axis=0), 10 ** np.nanmax(good, axis=0),
                            color=COLORS[opt], alpha=0.25, lw=0)
            ax.plot(centers, 10 ** np.nanmedian(good, axis=0), c=COLORS[opt], label=LABELS[opt])
    ax.set_xlabel("Time in [s]")
    ax.set_ylabel(ylabel)
    ax.semilogy()
    ax.legend(loc="upper right")
    plt.tight_layout()
    for path in paths:
        plt.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    args = parser.parse_args()

    for task_name in args.tasks:
        runs = load_seeds(task_name)
        runs = {opt: runs[opt] for opt in TASKS[task_name].figure_opts if opt in runs}
        key, ylabel = ("cd", "Chamfer distance") if "cd" in next(iter(runs.values()))[0][1]["best"] else ("loss", "Loss")
        name = "chamfer" if key == "cd" else "loss"
        plot_seeds_over_time(task_name, runs, key, ylabel, [os.path.join(PAPER_FIGURES_DIR, f"{task_name}_{name}_seeds.png")],
                             list(runs))
