"""
Paper figures from finished runs (no training), e.g.

    python -m experiments.figures --task catenoid
    python -m experiments.figures --task catenoid --runs gn_seed0 gn_seed4 --name seeds

Writes the paper figures to paper_figures/ (prefix <task>, or <task>_<exp> for exp != main, plus --suffix):
    <prefix>_heatmap.png                                  curvature of the best surfaces side by side, with colorbar
                                                          (<prefix>_surfaces: plain surfaces, for tasks without a curvature)
    <prefix>_loss.png                                     with --loss-terms: loss and weighted loss terms over time
and the interactive scenes to experiments/results/<task>/<exp>/k3d/:
    heatmap.html / surfaces.html                          the scene of the figure above
    heatmap_<opt>.html / surfaces_<opt>.html              one optimizer per file (e.g. for the README)
With --runs, only the given runs are rendered side by side in the same style, to k3d/<name>.html and k3d/<name>.png
(e.g. to compare seeds or inspect failures); --paper writes the PNG to paper_figures/<task>_<name>.png instead.
--starts adds a row above with each run's starting shape (its pretrained model, plain gray); --labels writes a label
below each column. A "|" in --runs starts a new row, and --row-labels writes a label left of each row.
--runs also writes the unlabelled grid (k3d/<name>_grid.png/.json); --combine places such grids side by side with
--titles, --labels and --row-labels, e.g.
    python -m experiments.figures --combine rockerarm/noise/noise bunny/noise/noise --name ins_noise --titles ...
--loss-terms plots the loss with the given weighted loss terms (dashed), e.g. --loss-terms strain for the JEB.
The PNG of the k3d scene is rendered with headless Chrome via selenium.
"""

import argparse
import base64
import io
import json
import os
import pathlib
import k3d
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from PIL import Image, ImageOps
from selenium import webdriver
from torch.func import vmap
from training.residuals import ResidualLibrary
from util.visualization.utils_mesh import get_mesh
from experiments.run import RESULTS_DIR
from experiments.tasks import TASKS
from experiments.plot import LABELS, load_runs, plot_over_time
from experiments.metrics import largest_component, project_to_model

PAPER_FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "paper_figures")


def rotation(axis, degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    i, j = [(1, 2), (2, 0), (0, 1)]["xyz".index(axis)]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def display_orientation(task, x):
    """Apply the display rotations task.heatmap["rotate"] = [(axis, degrees), ...] in order (z is up for the camera)."""
    R = np.eye(3)
    for axis, degrees in task.heatmap.get("rotate", []):
        R = rotation(axis, degrees) @ R
    return (x @ R.T).astype(x.dtype)


def pretrained_path(task_name, run_dir):
    """The pretrained model a run started from (named as in experiments.run)."""
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)
    args_str = "".join(f"_{k}{v}" for k, v in config["task_args"].items())
    return os.path.join(RESULTS_DIR, config["task"], "pretrained", f"seed{config['seed']}{args_str}.pt")


def surface_mesh(task, run_dir, N=256, attribute=True):
    """
    Marching-cubes mesh of the best model (or of the checkpoint run_dir, if it is a .pt file), with the task's surface
    attribute (|curvature|, log strain) if it has one and attribute is True.
    """
    model = task.model()
    path = run_dir if run_dir.endswith(".pt") else os.path.join(run_dir, "best.pt")
    model.load_state_dict(torch.load(path, map_location=torch.get_default_device()))
    bbox_min, bbox_max = (torch.tensor(b, dtype=torch.float64) for b in task.mesh_bbox)
    verts, faces = get_mesh(lambda x: model(x.double()), N=N, device=torch.get_default_device(), bbox_min=bbox_min, bbox_max=bbox_max, chunks=2)
    if getattr(task, "largest_component_only", False):
        component = largest_component(verts, faces)[0]
        verts, faces = np.asarray(component.vertices), np.asarray(component.faces)
    k = None
    if not attribute:
        pass
    elif hasattr(task, "surface_attribute"):
        k = task.surface_attribute(model, verts)
    elif hasattr(task, "curvature"):
        ## Curvature of the zero set at the vertices projected onto it: the marching-cubes vertices lie up to a cell off
        ## the surface, where the level sets of f can be curved differently if f is far from a distance function
        res_lib = ResidualLibrary(model)
        x = torch.tensor(verts, dtype=torch.float64)
        p, converged = project_to_model(model, res_lib, x)
        cell = (bbox_max - bbox_min).max().item() / N
        p = torch.where((converged & ((p - x).norm(dim=1) < cell))[:, None], p, x)
        k = vmap(getattr(res_lib, "_" + task.curvature), in_dims=(None, 0))(model.params, p).squeeze()
        k = k.abs().detach().cpu().numpy().astype(np.float32)
    return display_orientation(task, verts.astype(np.float32)), faces.astype(np.uint32), k


def k3d_scene(task, meshes, boundary_tasks=None, aspect=None):
    """
    Meshes side by side, viewed from slightly above with z up (as in the paper).
    The camera looks along +y rotated by task.heatmap["azimuth"] about z; the meshes are shifted along the screen's horizontal.
    The scene fits a window with aspect ratio (width:height) aspect, default len(meshes):1, both horizontally and
    vertically. The boundary points of each mesh are those of boundary_tasks[i] (default: task).
    """
    hm = task.heatmap
    a, e = np.deg2rad(hm["azimuth"]), np.deg2rad(hm["elevation"])
    right = np.array([np.cos(a), np.sin(a), 0])
    view = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])  ## from the center towards the camera
    verts_all = np.concatenate([verts for verts, _, _ in meshes]).astype(np.float64)
    center = (verts_all.min(0) + verts_all.max(0)) / 2
    width = float(np.ptp(verts_all @ right))  ## extent of one mesh along the screen's horizontal
    offsets = (np.arange(len(meshes)) - (len(meshes) - 1) / 2) * width * (1 + hm["gap"])
    aspect = aspect or len(meshes)

    fig = k3d.plot(height=800, grid_visible=False, axes_helper=0, menu_visibility=False,
                   background_color=0xffffff, camera_auto_fit=False, camera_fov=1.0)
    for (verts, faces, k), dx, bt in zip(meshes, offsets, boundary_tasks or [task] * len(meshes)):
        shift = (dx * right).astype(np.float32)
        if k is None:
            fig += k3d.mesh(verts + shift, faces, color=0xbbbbbb, side='double', flat_shading=False)
        else:
            fig += k3d.mesh(verts + shift, faces, attribute=k, color_range=list(hm["color_range"]),
                            color_map=k3d.basic_color_maps.Jet, side='double', flat_shading=False)
        if hasattr(bt, "pts_boundary"):
            pts = display_orientation(task, bt.pts_boundary.cpu().numpy().astype(np.float32))
            fig += k3d.points(pts + shift, color=0x00ff00, point_size=0.02 * width)
    ## Fit the scene horizontally (half width / tan(half horizontal fov)) and vertically (camera_fov is vertical)
    up = np.cross(right, view)
    height = float(np.ptp(verts_all @ up))
    distance = 0.55 * max((offsets[-1] - offsets[0] + width) / aspect, height) / np.tan(np.deg2rad(0.5))
    center = center - (center @ up - (verts_all @ up).min() - height / 2) * up  ## center vertically on the meshes
    fig.camera = [float(c) for c in [*(center + distance * view), *center, 0, 0, 1]]
    return fig


def k3d_screenshot(html_path, width, height, scale=2):
    """Render a k3d snapshot with headless Chrome and crop the white margins."""
    options = webdriver.ChromeOptions()
    for arg in ["--headless=new", f"--window-size={width},{height}", "--hide-scrollbars"]:
        options.add_argument(arg)
    driver = webdriver.Chrome(options=options)
    driver.set_script_timeout(300)
    driver.get(pathlib.Path(html_path).resolve().as_uri())
    png = driver.execute_async_script("""
        var scale = arguments[0], done = arguments[arguments.length - 1];
        (function wait() {
            if (typeof K3DInstance === 'undefined') return setTimeout(wait, 100);
            K3DInstance.then(function (k) { return k.getScreenshot(scale, true); })
                       .then(function (canvas) { done(canvas.toDataURL().split(',')[1]); });
        })();
    """, scale)
    driver.quit()
    img = Image.open(io.BytesIO(base64.b64decode(png))).convert("RGB")
    return img.crop(ImageOps.invert(img).getbbox())


def heatmap_figure(img, color_range, paths, width=7.0, ticks=None, labels=None, row_labels=None):
    """
    The rendered scene, with a colorbar on the left if color_range is given (Figure 1a), and optionally a label below
    each of the side-by-side surfaces (labels: one string per column, "" for none) and, without a colorbar, a label
    left of each row (row_labels: list of (label, vertical center of the row in image pixels)).
    """
    margin = 0.08 if labels else 0.0  ## fraction of the figure height below the image for the labels
    left = 0.12 if row_labels else 0.0  ## fraction of the figure width left of the image for the row labels
    with plt.rc_context({"font.family": "serif", "font.serif": ["cmr10"], "axes.formatter.use_mathtext": True,
                         "mathtext.fontset": "cm"}):
        if color_range is None:
            fig = plt.figure(figsize=(width, (1 - left) * width * img.height / img.width / (1 - margin)))
            ax_img = fig.add_axes([left, margin, 1 - left, 1 - margin])
            for label, y in row_labels or []:
                ax_img.text(-0.02 * img.width, y, label, ha="right", va="center", fontsize=10)
        else:
            fig = plt.figure(figsize=(width, 0.9 * width * img.height / img.width / (1 - margin)))
            ax_img = fig.add_axes([0.13, margin, 0.87, 1.0 - margin])
            ax_cbar = fig.add_axes([0.02, 0.12, 0.015, 0.76])
            fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*color_range), cmap="jet"), cax=ax_cbar,
                         ticks=np.linspace(*color_range, 6) if ticks is None else ticks)
        ax_img.imshow(img)
        ax_img.axis("off")
        for i, label in enumerate(labels or []):
            ax_img.text((i + 0.5) * img.width / len(labels), img.height * 1.02, label, ha="center", va="top", fontsize=10)
        for path in paths:
            fig.savefig(path, dpi=300)
        plt.close(fig)


def panel_figure(grids, path, width=7.0, titles=None, labels=None, row_labels=None, fontsize=12):
    """
    Several --runs grids (k3d/<name>_grid.png with their layout in <name>_grid.json) side by side, with a title above
    each grid, a label below each column of every grid and a label left of each row (all in fontsize points).
    """
    imgs = [Image.open(g + ".png").convert("RGB") for g in grids]
    layouts = [json.load(open(g + ".json")) for g in grids]
    gap = imgs[0].width // 15
    img = Image.new("RGB", (sum(i.width for i in imgs) + gap * (len(imgs) - 1), max(i.height for i in imgs)), "white")
    x, col_x, title_x = 0, [], []
    for grid_img, layout in zip(imgs, layouts):
        img.paste(grid_img, (x, 0))
        col_x += [x + c for c in layout["col_centers"]]
        title_x.append(x + grid_img.width / 2)
        x += grid_img.width + gap
    pt = fontsize / 72  ## inches
    top, bottom, left = (2.2 * pt if titles else 0), (2.2 * pt if labels else 0), (5 * pt if row_labels else 0)
    img_h = (width - left) * img.height / img.width
    with plt.rc_context({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm"}):
        fig = plt.figure(figsize=(width, img_h + top + bottom))
        h = img_h + top + bottom
        ax = fig.add_axes([left / width, bottom / h, 1 - left / width, img_h / h])
        ax.imshow(img)
        ax.axis("off")
        for t, xc in zip(titles or [], title_x):
            ax.text(xc, -0.01 * img.height, t, ha="center", va="bottom", fontsize=fontsize)
        for i, xc in enumerate(col_x if labels else []):
            ax.text(xc, 1.01 * img.height, labels[i % len(labels)], ha="center", va="top", fontsize=fontsize)
        for label, yc in zip(row_labels or [], layouts[0]["row_centers"]):
            ax.text(-0.01 * img.width, yc, label, ha="right", va="center", fontsize=fontsize)
        fig.savefig(path, dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, help="required except with --combine")
    parser.add_argument("--combine", nargs="*", help="place --runs grids side by side, given as <task>/<exp>/<name> "
                        "(e.g. bunny/noise/noise); writes paper_figures/<name>.png with --name")
    parser.add_argument("--titles", nargs="*", help="--combine: a title above each grid")
    parser.add_argument("--exp", default="main")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--suffix", default="", help="run name suffix after the optimizer, e.g. _strain_clip1000")
    parser.add_argument("--runs", nargs="*", help='only render these runs side by side, e.g. gn_seed0 gn_seed4; "|" starts a new row')
    parser.add_argument("--row-labels", nargs="*", help="--runs: a label left of each row (not with --starts)")
    parser.add_argument("--name", default="runs", help="figure name for --runs")
    parser.add_argument("--paper", action="store_true", help="--runs: write the PNG to paper_figures/")
    parser.add_argument("--device", default="cuda", help="cpu works too, but the renders take much longer")
    parser.add_argument("--starts", action="store_true", help="--runs: add a row with the starting shapes")
    parser.add_argument("--labels", nargs="*", help='--runs: a label below each column, e.g. "seed 0" "seed 1" "" ""')
    parser.add_argument("--loss-terms", nargs="*", default=[], help="plot the loss with these weighted loss terms, e.g. strain")
    args = parser.parse_args()

    if args.combine:
        grids = []
        for g in args.combine:
            t, e, n = g.split("/")
            grids.append(os.path.join(RESULTS_DIR, t, e, "k3d", f"{n}_grid"))
        panel_figure(grids, os.path.join(PAPER_FIGURES_DIR, f"{args.name}.png"), titles=args.titles,
                     labels=args.labels, row_labels=args.row_labels)
        raise SystemExit
    torch.set_default_device(args.device)
    task = TASKS[args.task]()
    exp_dir = os.path.join(RESULTS_DIR, args.task, args.exp)
    k3d_dir = os.path.join(exp_dir, "k3d" + args.suffix)
    os.makedirs(k3d_dir, exist_ok=True)
    os.makedirs(PAPER_FIGURES_DIR, exist_ok=True)
    if args.runs:
        ## Chosen runs side by side (e.g. different solutions or failure modes), in the style of the heatmap figure.
        ## Each run is meshed with its own task settings (e.g. ring separation, bounding box) from its config.json.
        rows = [[]]
        for run in args.runs:
            rows.append([]) if run == "|" else rows[-1].append(run)

        def render_row(row, html_path, starts=False):
            run_tasks = []
            for run in row:
                with open(os.path.join(exp_dir, run, "config.json")) as f:
                    run_tasks.append(TASKS[args.task](**json.load(f)["task_args"]))
            if starts:
                meshes = [surface_mesh(t, pretrained_path(args.task, os.path.join(exp_dir, run)), attribute=False)
                          for t, run in zip(run_tasks, row)]
            else:
                meshes = [surface_mesh(t, os.path.join(exp_dir, run)) for t, run in zip(run_tasks, row)]
            with open(html_path, "w") as f:
                f.write(k3d_scene(task, meshes, run_tasks, aspect=0.8 * len(meshes)).get_snapshot())
            return k3d_screenshot(html_path, 800 * len(meshes), 1000)

        html_path = os.path.join(k3d_dir, f"{args.name}.html")
        png_path = os.path.join(PAPER_FIGURES_DIR, f"{args.task}_{args.name}.png") if args.paper else html_path[:-5] + ".png"
        imgs = [render_row(row, html_path if i == 0 else html_path[:-5] + f"_row{i}.html") for i, row in enumerate(rows)]
        if args.starts:
            imgs = [render_row(rows[0], html_path[:-5] + "_starts.html", starts=True)] + imgs
        ## Stack the rows, centered, with a gap of a tenth of a row
        gap = imgs[-1].height // 10
        img = Image.new("RGB", (max(i.width for i in imgs), sum(i.height for i in imgs) + gap * (len(imgs) - 1)), "white")
        y, centers = 0, []
        for row_img in imgs:
            img.paste(row_img, ((img.width - row_img.width) // 2, y))
            centers.append(y + row_img.height / 2)
            y += row_img.height + gap
        ## The grid without labels and its layout, for --combine
        last = imgs[-1]
        n_cols = len(rows[-1])
        col_centers = [(img.width - last.width) / 2 + (i + 0.5) * last.width / n_cols for i in range(n_cols)]
        img.save(html_path[:-5] + "_grid.png")
        with open(html_path[:-5] + "_grid.json", "w") as f:
            json.dump({"row_centers": centers, "col_centers": col_centers}, f)
        row_labels = list(zip(args.row_labels, centers)) if args.row_labels else None
        heatmap_figure(img, task.heatmap.get("color_range"), [png_path], ticks=task.heatmap.get("ticks"),
                       labels=args.labels, row_labels=row_labels)
        for row in rows:
            print(f"{args.name} order (left to right):", ", ".join(row))
        raise SystemExit
    runs = load_runs(exp_dir, [opt + args.suffix for opt in task.figure_opts], args.seed)
    runs = {name.removesuffix(args.suffix): run for name, run in runs.items()}
    prefix = (args.task if args.exp == "main" else f"{args.task}_{args.exp.replace('/', '_')}") + args.suffix
    out = lambda name: [os.path.join(PAPER_FIGURES_DIR, f"{prefix}_{name}.png")]

    ## Training curves of seed 0 with weighted loss terms (the curves over seeds are made by experiments.seeds)
    if args.loss_terms:
        plot_over_time(runs, "loss", "Loss", out("loss"), terms={k: getattr(task, f"{k}_weight", 1.0) for k in args.loss_terms})

    ## Best surfaces side by side: curvature heatmaps, or plain surfaces
    name = "heatmap" if "color_range" in task.heatmap else "surfaces"
    meshes = {opt: surface_mesh(task, os.path.join(exp_dir, f"{opt}{args.suffix}_seed{args.seed}")) for opt in runs}
    for opt, mesh in meshes.items():
        with open(os.path.join(k3d_dir, f"{name}_{opt}.html"), "w") as f:
            f.write(k3d_scene(task, [mesh]).get_snapshot())
    html_path = os.path.join(k3d_dir, f"{name}.html")
    with open(html_path, "w") as f:
        f.write(k3d_scene(task, list(meshes.values())).get_snapshot())
    heatmap_figure(k3d_screenshot(html_path, 800 * len(meshes), 800), task.heatmap.get("color_range"), out(name),
                   ticks=task.heatmap.get("ticks"))
    print(f"{name} order (left to right):", ", ".join(LABELS[opt] for opt in meshes))
