"""
Shared plotting helpers: optimizer labels and colors, loading finished runs, and training curves of single runs.
"""

import json
import os
import matplotlib.pyplot as plt

LABELS = {"adam": "Adam", "lbfgs": "LBFGS", "gn": "GN",
          "lm": "LM", "adam_lbfgs": r"Adam $\to$ LBFGS", "adam_gn": r"Adam $\to$ GN"}
COLORS = {opt: plt.get_cmap('tab10')(i) for i, opt in enumerate(LABELS)}


def load_runs(exp_dir, names, seed):
    """{name: (log, evals)} of the finished runs <name>_seed<seed> in exp_dir."""
    runs = {}
    for name in names:
        run_dir = os.path.join(exp_dir, f"{name}_seed{seed}")
        if os.path.exists(os.path.join(run_dir, "evals.json")):
            with open(os.path.join(run_dir, "log.json")) as f, open(os.path.join(run_dir, "evals.json")) as g:
                runs[name] = json.load(f), json.load(g)
    return runs


def plot_over_time(runs, key, ylabel, paths, terms={}):
    """
    One curve per run {opt: (log, evals)}: the loss at every iteration (key "loss") or an evaluated metric.
    terms: {name: weight} of loss terms drawn dashed below the loss (key "loss" only), e.g. the JEB's strain.
    """
    fig, ax = plt.subplots(1, 1, figsize=(5, 3))
    for opt, (log, evals) in runs.items():
        if key == "loss":
            t, v = log["time"], log["loss"]
        else:
            t, v = zip(*[(e["time"], e[key]) for e in evals["over_time"]])
        ax.plot(t, v, label=LABELS[opt], c=COLORS[opt])
        for term, weight in terms.items():
            ax.plot(t, [weight * x if x is not None else float('nan') for x in log[term]], c=COLORS[opt], ls='--', lw=0.8)
    for term in terms:
        ax.plot([], [], c='gray', ls='--', lw=0.8, label=f"{term} term")
    ax.set_xlabel("Time in [s]")
    ax.set_ylabel(ylabel)
    ax.semilogy()
    ax.legend(loc="upper right")
    plt.tight_layout()
    for path in paths:
        plt.savefig(path, dpi=300)
    plt.close(fig)
