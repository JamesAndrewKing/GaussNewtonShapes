"""
Cost of one optimizer update against the parameter count p and the number of residuals N (no training), Figure 1:

    python -m experiments.scaling
    python -m experiments.scaling --widths 32 64 --ns 1000 4000

Times the update direction of GN with the dense p x p system J^T J (GaussNewtonNew.calculate_update), with the
N x N system J J^T (Woodbury, calculate_update_woodbury), and matrix-free by conjugate gradients with a randomized Nystrom
preconditioner of rank 100 (calculate_update_cg), and an Adam step (loss, backward, step) for reference. CG stops at a
relative residual of 1e-8 (at most 1000 iterations); the iteration count and the time of the Nystrom sketch (included in
the total) are stored with the result.
The residuals are those of the implicit neural shapes (data, normal, eikonal; first derivatives in x), N/3 random points
in [-1, 1]^3 each, on a sine network with 3 hidden layers of the given width.
Writes to experiments/results/scaling/ (new measurements are merged into an existing scaling.json):
    scaling.json        median time per update, peak GPU memory, or "oom" per configuration
    scaling.md          the same as a table
and paper_figures/scaling.png: time and memory against p at N = 1 000, 16 000 and 64 000, with the GPU memory limit.
Configurations above the GPU memory count as out of memory (under Windows they spill into system memory instead).
With --plot-only, the figure and the table are made from scaling.json without measuring.
"""

import argparse
import json
import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from models.model_architecture import GeneralNet
from training.residuals import ResidualLibrary, ResidualTerm, compute_loss
from training.optimizers import GaussNewtonNew
from experiments.run import RESULTS_DIR

OUT_DIR = os.path.join(RESULTS_DIR, "scaling")
VARIANTS = ["dense", "woodbury", "cg", "adam"]
LABELS = {"dense": r"GN, dense $J^TJ$", "woodbury": r"GN, Woodbury $JJ^T$", "cg": "GN, matrix-free", "adam": "Adam"}
MAX_GB = 16.0  ## GPU memory (RTX 5080); dense (Woodbury) configurations whose p x p (N x N) matrix alone exceeds a third of it are not tried
COLORS = {"dense": "tab:green", "woodbury": "tab:pink", "cg": "black", "adam": "tab:blue"}  ## GN and Adam as in the paper figures


def setup(width, n, seed=0):
    torch.manual_seed(seed)
    model = GeneralNet(ks=[3, width, width, width, 1], act=torch.sin)
    res_lib = ResidualLibrary(model)
    pts = lambda: 2 * torch.rand([n // 3, 3], dtype=torch.float64) - 1
    normals = torch.nn.functional.normalize(torch.randn([n // 3, 3], dtype=torch.float64), dim=1)
    res_terms = {
        "data":    ResidualTerm(res_lib._data,    1.0,  pts(), vals=0),
        "eikonal": ResidualTerm(res_lib._eikonal, 1e-2, pts()),
        "normal":  ResidualTerm(res_lib._normal,  1.0,  pts(), normals),
    }
    return model, res_terms


def timed(fn, repeats, max_seconds=60):
    """Median wall-clock time of fn() after one warm-up call, and the peak GPU memory in GB."""
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if sum(times) > max_seconds:
            break
    return float(np.median(times)), torch.cuda.max_memory_allocated() / 1e9


def measure(width, n, variant, repeats):
    model, res_terms = setup(width, n)
    p = sum(q.numel() for q in model.parameters())
    if variant == "dense" and 8 * p ** 2 / 1e9 > MAX_GB / 3:  ## J^T J, J^T J + eps I and the solver's copy
        return p, "oom"
    if variant == "woodbury" and 8 * n ** 2 / 1e9 > MAX_GB / 3:  ## the same for the N x N matrix J J^T
        return p, "oom"
    gn = GaussNewtonNew(model, res_terms)
    if variant == "adam":
        optim = torch.optim.Adam(model.parameters(), lr=1e-3)
        params = dict(model.named_parameters())
        def fn():
            optim.zero_grad()
            compute_loss(params, res_terms).backward()
            optim.step()
    else:
        fn = {"dense": gn.calculate_update, "woodbury": gn.calculate_update_woodbury, "cg": gn.calculate_update_cg}[variant]
    try:
        if variant == "cg":
            return p, (*timed(fn, repeats), gn.cg_info["iterations"], gn.cg_info["sketch_time"])
        return p, timed(fn, repeats)
    except torch.cuda.OutOfMemoryError:
        return p, "oom"
    finally:
        del model, res_terms, gn
        torch.cuda.empty_cache()


def fits(r):
    return r["result"] != "oom" and r["result"][1] <= MAX_GB


def summary_plot(results, path, ns=(1000, 16000, 64000)):
    """
    Time and peak memory per update against p at a few N: GN dense and Woodbury, Adam for reference.
    Configurations that do not fit into the GPU memory are marked with a cross at the top.
    """
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    styles = dict(zip(ns, ["-", "--", ":"]))
    for j, (ax, ylabel) in enumerate(zip(axs, ["Time per update in [s]", "Peak memory in [GB]"])):
        for v in ["dense", "woodbury", "cg", "adam"]:
            for n in ns:
                rows = sorted((r for r in results if (r["kind"], r["variant"], r["n"]) == ("ins", v, n)), key=lambda r: r["p"])
                pts = [(r["p"], r["result"][j]) for r in rows if fits(r)]
                if pts:
                    ax.plot(*zip(*pts), c=COLORS[v], ls=styles[n], marker=".")
                out = [r["p"] * {"dense": 0.9, "woodbury": 1.1}.get(v, 1) for r in rows if not fits(r)]  ## side by side
                ax.scatter(out, [0.97] * len(out), marker="x", color=COLORS[v], transform=ax.get_xaxis_transform(),
                           clip_on=False)
        ax.set_xlabel("Number of parameters $p$")
        ax.set_ylabel(ylabel)
        ax.loglog()
    axs[1].set_ylim(top=MAX_GB * 4)  ## room for the label above the memory limit
    axs[1].axhline(MAX_GB, c="gray", lw=0.8)
    axs[1].text(axs[1].get_xlim()[0] * 1.15, MAX_GB * 1.2, "GPU memory", color="gray", fontsize=8)
    for v in ["dense", "woodbury", "cg", "adam"]:
        axs[0].plot([], [], c=COLORS[v], label=LABELS[v])
    for n in ns:
        axs[0].plot([], [], c="gray", ls=styles[n], label=f"$N$ = {n:,}")
    axs[0].scatter([], [], marker="x", c="gray", label="out of memory")
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=8, loc="center left", bbox_to_anchor=(0.83, 0.5))
    plt.tight_layout(rect=(0, 0, 0.83, 1))
    plt.savefig(path, dpi=300)
    plt.close(fig)


def table(results):
    rows = ["| residuals | width | p | N | " + " | ".join(LABELS[v] + " (s / GB [/ CG iterations])" for v in VARIANTS) + " |",
            "|---" * (4 + len(VARIANTS)) + "|"]
    configs = sorted({(r["kind"], r["width"], r["p"], r["n"]) for r in results if r["kind"] == "ins" and r["variant"] in VARIANTS})
    for kind, width, p, n in configs:
        cells = []
        for v in VARIANTS:
            res = next((r["result"] for r in results if (r["kind"], r["width"], r["n"], r["variant"]) == (kind, width, n, v)), None)
            cells.append("-" if res is None else "OOM" if res == "oom" else
                         f"{res[0]:.2e} / {res[1]:.2f}" + (f" / {res[2]} it (sketch {res[3]:.2e} s)" if len(res) > 2 else ""))
        rows.append(f"| {kind} | {width} | {p} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[16, 32, 64, 128, 256])
    parser.add_argument("--ns", nargs="+", type=int, default=[1000, 16000, 64000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--plot-only", action="store_true", help="only make the figure and the table from scaling.json")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    json_path = os.path.join(OUT_DIR, "scaling.json")
    data = dict(results=[])
    if os.path.exists(json_path):
        with open(json_path) as f:
            data = json.load(f)
    if not args.plot_only:
        torch.set_default_device("cuda")
        data.update(device=torch.cuda.get_device_name(0), torch=torch.__version__)
        key = lambda r: (r["kind"], r["width"], r["n"], r["variant"])
        for width in args.widths:
            for n in args.ns:
                for variant in args.variants:
                    p, res = measure(width, n, variant, args.repeats)
                    new = dict(kind="ins", width=width, p=p, n=n, variant=variant, result=res)
                    data["results"] = [r for r in data["results"] if key(r) != key(new)] + [new]
                    print(width, p, n, variant, res, flush=True)
                    with open(json_path, "w") as f:
                        json.dump(data, f, indent=1)
    results = data["results"]
    summary_plot(results, os.path.join(os.path.dirname(os.path.dirname(__file__)), "paper_figures", "scaling.png"))
    with open(os.path.join(OUT_DIR, "scaling.md"), "w") as f:
        f.write(f"## Cost per update on {data['device']}, float64\n\n{table(results)}\n")
    print(table(results))
