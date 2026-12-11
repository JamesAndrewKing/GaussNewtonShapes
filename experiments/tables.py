"""
The tables of the paper and the numbers quoted in its text, from the finished runs (no training):

    python -m experiments.tables

Writes experiments/results/tables.tex (LaTeX table bodies, best value per column in bold) and prints it.
Tables over seeds report the median over the seeds of the best model (lowest loss) of each run; the others use seed 0.
Run labels such as "(1 alt.)" count the seeds that reach an alternative solution or fail (experiments.seeds.outcome).
Table 8 counts the residuals after one resampling at the best GN model of seed 0 (random, so with torch seed 0), which
needs the task data (CPU).
With --sweeps, the eikonal weight sweeps of experiments/sweeps.sh are listed as well.
"""

import argparse
import json
import os
import numpy as np
import torch
from training.residuals import ResidualLibrary
from experiments.run import RESULTS_DIR, BASE_OPT
from experiments.tasks import TASKS
from experiments.plot import LABELS
from experiments.seeds import load_seeds, outcome

OPTS = ["adam", "lbfgs", "gn"]
NAMES = {"catenoid": "Catenoid", "enneper": "Enneper", "cone": "Cone", "rockerarm": "Rocker arm", "bunny": "Bunny",
         "jeb": "Jet engine bracket"}


def evals(task, exp, run):
    """The best model's metrics of results/<task>/<exp>/<run>, with the iterations and time of the whole run."""
    with open(os.path.join(RESULTS_DIR, task, exp, run, "evals.json")) as f:
        e = json.load(f)
    return {**e["best"], "iters": e["final"]["iters"], "time": e["final"]["time"]}


def sci(x):
    """1.3e-06 -> $1.3\\cdot10^{-6}$"""
    if isinstance(x, str):
        return x
    if not np.isfinite(x):  ## no surface found
        return "n/a"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def dec(x, digits=3):
    """0.9734 -> $0.973$ (normal consistency, eikonal and strain residuals)"""
    return x if isinstance(x, str) else f"${x:.{digits}f}$"


def bold(s):
    return "$\\mathbf{" + s.strip("$") + "}$"


def bold_best(rows, cols, higher=(), digits={}):
    """
    Bold the lowest value of each column in cols (the highest for columns in higher), in place; rows: [[label, v...]].
    Columns in digits ({column: decimals}) are written as decimals instead of in scientific notation.
    """
    for c in cols:
        vals = [r[c] for r in rows if not isinstance(r[c], str)]
        best = (max(vals) if c in higher else min(vals)) if vals else None
        for r in rows:
            if isinstance(r[c], str):
                continue
            s = dec(r[c], digits[c]) if c in digits else sci(r[c])
            r[c] = bold(s) if r[c] == best else s


def tabular(rows, fmt=sci):
    return "\n".join("    " + " & ".join(fmt(c) if not isinstance(c, str) else c for c in r) + " \\\\" for r in rows)


def run_label(task, opt, seed_runs):
    oc = [outcome(task, e) for _, e in seed_runs]
    notes = [f"{oc.count(o)} {w}" for o, w in [("alternative", "alt."), ("failed", "failed")] if oc.count(o)]
    return LABELS[opt] + (f" ({', '.join(notes)})" if notes else "")


def median(seed_runs, key):
    return float(np.median([e["best"][key] if key != "iters" else e["final"]["iters"] for _, e in seed_runs]))


def surfaces_table(tasks):
    """Tables 3 and 4: Chamfer distance, interface error, curvature residual, iterations."""
    out = []
    for t in tasks:
        runs = load_seeds(t)
        rows = [[run_label(t, o, runs[o])] + [median(runs[o], k) for k in ["cd", "interface_rms", "curv_rms"]]
                + [f"{median(runs[o], 'iters'):.0f}"] for o in OPTS]
        bold_best(rows, [1, 2, 3])
        out.append(f"  % {NAMES[t]}\n" + tabular(rows))
    return "\n  \\midrule\n".join(out)


def ins_table():
    """Table 5: Chamfer distance, point-to-surface error, normal consistency, eikonal residual, iterations."""
    out = []
    for t in ["rockerarm", "bunny"]:
        runs = load_seeds(t)
        rows = [[LABELS[o]] + [median(runs[o], k) for k in ["cd", "interface_rms", "normal_consistency", "eikonal_rms"]]
                + [f"{median(runs[o], 'iters'):.0f}"] for o in OPTS]
        bold_best(rows, [1, 2, 3, 4], higher=(3,), digits={3: 3, 4: 3})
        out.append(f"  % {NAMES[t]}\n" + tabular(rows))
    return "\n  \\midrule\n".join(out)


def sparse_table():
    """Table 6, seed 0: Chamfer distance, point-to-surface error of the training and of the held-out points."""
    out = []
    for o in OPTS:
        rows = []
        for frac in [1.0, 0.2, 0.05]:
            row = [LABELS[o] if frac == 1.0 else "", f"{frac:.0%}".replace("%", "\\%")]
            for t in ["rockerarm", "bunny"]:
                e = evals(t, "main", f"{o}_seed0") if frac == 1.0 else evals(t, "sparse", f"{o}_subsample_fraction{frac}_seed0")
                row += [e["cd"], e["interface_rms"], e.get("held_out_rms", "-") if frac < 1 else "-"]
            rows.append(row)
        out.append(tabular(rows))
    return "\n  \\midrule\n".join(out)


def jeb_table():
    """Table 7 (3 seeds): loss, interface error, design-region violation, connected seeds, normal consistency, strain residual (RMS), iterations."""
    runs = load_seeds("jeb")
    rows = []
    for o in OPTS:
        sr = runs[o]
        connected = sum(e["best"]["n_components"] == 1 for _, e in sr)
        strain = float(np.median([np.sqrt(e["best"]["strain_mean"]) for _, e in sr]))
        rows.append([LABELS[o], median(sr, "loss"), median(sr, "interface_rms"), median(sr, "design_region_violation"),
                     f"{connected}/{len(sr)}", median(sr, "normal_consistency"), strain, f"{median(sr, 'iters'):.0f}"])
    bold_best(rows, [1, 2, 3, 5, 6], higher=(5,), digits={5: 3, 6: 1})
    return tabular(rows)


def problem_sizes_table():
    """Table 8: p, N after one resampling at the best GN model of seed 0, Jacobian size, regularization, time per step."""
    torch.set_default_device("cpu")
    rows = []
    for t in NAMES:
        task = TASKS[t]()
        model = task.model()
        run_dir = os.path.join(RESULTS_DIR, t, "main", "gn_seed0")
        model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu"))
        torch.manual_seed(0)  ## the surface samples (randomly shifted grid) and the JEB's subsamples are random
        res_terms = task.res_terms(ResidualLibrary(model), "gn")
        task.update(res_terms, model, 0.0)
        n = sum(len(r.points) for r in res_terms.values())
        p = sum(q.numel() for q in model.parameters())
        e = evals(t, "main", "gn_seed0")
        eps = task.opt_defaults["gn"]["regularization"]
        rows.append([NAMES[t], f"{p:,}".replace(",", "\\,"), f"{n:,}".replace(",", "\\,"),
                     f"{round(n * p * 8 / 1e6):,}".replace(",", "\\,") + "\\,MB", f"$10^{{{int(np.log10(eps))}}}$",
                     f"{e['time'] / e['iters']:.2f}\\,[s]"])
    return tabular(rows)


def noise_table():
    """Table 9: Chamfer distance, median over 5 seeds, against the noise level (0: the main runs)."""
    rows = []
    for o in OPTS:
        row = [LABELS[o]]
        for t in ["rockerarm", "bunny"]:
            row.append(median(load_seeds(t)[o], "cd"))
            for n in ["0.0025", "0.005", "0.01"]:
                row.append(float(np.median([evals(t, "noise", f"{o}_noise{n}_seed{s}")["cd"] for s in range(5)])))
        rows.append(row)
    bold_best(rows, range(1, 9))
    return tabular(rows)


def adam_variants_table():
    """Table 10, seed 0: Chamfer distance of Adam with larger networks, schedules and a longer budget, against GN."""
    specs = [("GN", "$3 \\times 32$", "600\\,[s]", "main", "gn_seed0"),
             ("Adam", "$3 \\times 32$", "600\\,[s]", "main", "adam_seed0"),
             ("Adam", "$3 \\times 64$", "600\\,[s]", "capacity", "adam_width64_seed0"),
             ("Adam", "$3 \\times 128$", "600\\,[s]", "capacity", "adam_width128_seed0"),
             ("Adam", "$4 \\times 256$", "600\\,[s]", "capacity", "adam_width256_depth4_seed0"),
             ("Adam, cosine annealing", "$3 \\times 32$", "600\\,[s]", "capacity", "adam_cosine_seed0"),
             ("Adam, warm restarts", "$3 \\times 32$", "600\\,[s]", "capacity", "adam_restarts_seed0"),
             ("Adam", "$3 \\times 32$", "3600\\,[s]", "adam_3600", "adam_seed0")]
    rows = [[o, net, b] + [evals(t, exp, run)["cd"] for t in ["rockerarm", "bunny"]] for o, net, b, exp, run in specs]
    bold_best(rows, [3, 4])
    return tabular(rows)


def lm_hybrids_table():
    """Table 11, seed 0: GN against LM and the hybrids; Chamfer distance, and loss and interface error on the JEB."""
    opts = ["gn", "lm", "adam_lbfgs", "adam_gn"]
    rows = [[NAMES[t], "Chamfer distance"] + [evals(t, "main", f"{o}_seed0")["cd"] for o in opts]
            for t in ["catenoid", "enneper", "cone", "rockerarm", "bunny"]]
    rows += [["JEB", name] + [evals("jeb", "main", f"{o}_seed0")[k] for o in opts]
             for name, k in [("loss", "loss"), ("interface error", "interface_rms")]]
    for r in rows:  ## best per row
        best = min(r[2:])
        r[2:] = [bold(sci(v)) if v == best else sci(v) for v in r[2:]]
    return tabular(rows)


def text_numbers():
    """Numbers quoted in the text."""
    lines = []
    for t in ["rockerarm", "bunny"]:
        gn = evals(t, "eikonal_check", "gn_eik0.1_seed0")["eikonal_rms"]
        lb = evals(t, "main", "lbfgs_seed0")["eikonal_rms"]
        lines.append(f"% Section 4.3, {NAMES[t]}: eikonal residual of GN with weight 0.1 {gn:.3f}, of LBFGS {lb:.3f} (seed 0)")
    for s in [3, 4]:
        cd = evals("enneper", "eikonal_switchoff", f"adam_no_switchoff_seed{s}")["cd"]
        lines.append(f"% Appendix E: Enneper, Adam seed {s} with the eikonal term kept on: Chamfer distance {cd:.1e}")
    for t in ["rockerarm", "bunny"]:
        n = len(TASKS[t](subsample_fraction=0.05).pts)
        lines.append(f"% Table 6: {NAMES[t]} with 5% of the points: {n} training points")
    return "\n".join(lines)


def sweeps_table():
    """Eikonal weight sweeps (experiments/sweeps.sh), seed 0: Chamfer distance per weight; the chosen weight is the main run."""
    lines = []
    for t in ["catenoid", "enneper", "cone", "rockerarm", "bunny"]:
        task = TASKS[t]()
        for o in OPTS + ["lm"]:
            cells = []
            for w in [1, 0.1, 0.01, 0.001, 0.0001]:
                if w == task.eikonal_weights[BASE_OPT.get(o, o)]:
                    exp, run = "main", f"{o}_seed0"
                elif o == "lbfgs" and t in ["catenoid", "enneper", "cone"]:
                    exp, run = "lbfgs_sweep", f"lbfgs_wolfe_eik{w}_seed0"
                else:
                    exp, run = ("eikonal_sweep" if t in ["catenoid", "enneper", "cone"] else "eikonal_check"), f"{o}_eik{w}_seed0"
                path = os.path.join(RESULTS_DIR, t, exp, run, "evals.json")
                cells.append(sci(evals(t, exp, run)["cd"]) if os.path.exists(path) else "-")
            lines.append(f"    {NAMES[t]} & {LABELS[o]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweeps", action="store_true", help="also list the eikonal weight sweeps")
    args = parser.parse_args()

    sections = [
        ("Table 3: Plateau's problem (median over 5 seeds)", surfaces_table(["catenoid", "enneper"])),
        ("Table 4: developable surfaces (median over 5 seeds)", surfaces_table(["cone"])),
        ("Table 5: implicit neural shapes (median over 5 seeds)", ins_table()),
        ("Table 6: sparse data (seed 0), rocker arm then bunny: Chamfer, train, held out", sparse_table()),
        ("Table 7: jet engine bracket (median over 3 seeds)", jeb_table()),
        ("Table 8: problem sizes of the GN runs", problem_sizes_table()),
        ("Table 9: noisy data (median over 5 seeds), rocker arm then bunny: noise 0, 0.25%, 0.5%, 1%", noise_table()),
        ("Table 10: Adam variants (seed 0), rocker arm and bunny", adam_variants_table()),
        ("Table 11: LM and hybrids (seed 0)", lm_hybrids_table()),
        ("Numbers in the text", text_numbers()),
    ]
    if args.sweeps:
        sections.append(("Eikonal weight sweeps (seed 0): weight 1, 0.1, 0.01, 0.001, 0.0001", sweeps_table()))
    tex = "\n\n".join(f"%% {title}\n{body}" for title, body in sections) + "\n"
    with open(os.path.join(RESULTS_DIR, "tables.tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    print(tex)
