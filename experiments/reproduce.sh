#!/bin/bash
## Every training run, table and figure of the paper. Run from the repository root:
##
##     bash experiments/reproduce.sh                  # everything (about 52 hours of training time, plus evaluation)
##     bash experiments/reproduce.sh main tables      # only some sections (names below)
##     DRY=1 bash experiments/reproduce.sh            # list what is not done yet (tables and figures always), without running anything
##
## Runs that already have an evals.json are skipped, so the script can be interrupted and restarted. Budgets are
## seconds of training time (evaluation excluded), so the number of iterations, and with it the results, depend on the
## GPU; run one job at a time, without other GPU load. Seeds fix the initialization and the sampling, but GPU kernels
## are not bitwise deterministic. Each run's settings, including the git commit, are in its config.json.
## The defaults of the tasks (experiments/tasks/) are the settings of the paper; the arguments below are all that changes.
## The eikonal weight sweeps behind these defaults are in experiments/sweeps.sh.
## Our runs: RTX 5080 (16 GB), driver 591.86, Python 3.12.7, torch 2.7.1+cu128, float64.

cd "$(dirname "$0")/.."
R=experiments/results

go() {  ## task opt seed budget exp [more run.py arguments]; the run directory name is built as in run.py
  local t=$1 o=$2 s=$3 b=$4 e=$5; shift 5
  local name=$(python -c "
import json, sys
args, tag, i = {}, '', 0
a = sys.argv[1:]
while i < len(a):
    if a[i] == '--tag': tag = a[i + 1]; i += 2
    elif a[i] == '--task-args':
        i += 1
        while i < len(a) and not a[i].startswith('--'):
            k, v = a[i].split('=', 1); args[k] = json.loads(v.lower()); i += 1
    else: i += 1
print('$o' + tag + ''.join(f'_{k}{v}' for k, v in args.items()) + '_seed$s')" "$@" | tr -d '\r')
  if [ -f $R/$t/$e/$name/evals.json ]; then echo "skip $t/$e/$name"; return; fi
  if [ -n "$DRY" ]; then echo "to run: $t/$e/$name"; return; fi
  mkdir -p $R/$t/$e
  echo "$(date +%H:%M) $t/$e/$name"
  python -m experiments.run --task $t --opt $o --seed $s --budget $b --exp $e "$@" > $R/$t/$e/$name.log 2>&1 || echo "FAILED $t/$e/$name"
}
py() {  ## python, or only print the command with DRY=1
  if [ -n "$DRY" ]; then echo "to run: python $*"; else python "$@"; fi
}
want() { [ ${#SECTIONS[@]} -eq 0 ] || [[ " ${SECTIONS[*]} " == *" $1 "* ]]; }
SECTIONS=("$@")
BUDGET=(catenoid 1200 enneper 1200 cone 1200 rockerarm 600 bunny 600 jeb 1200)
budget() { for ((i = 0; i < ${#BUDGET[@]}; i += 2)); do [ ${BUDGET[i]} = $1 ] && echo ${BUDGET[i+1]}; done; }

## main: Sections 4.1-4.4 (Tables 3, 4, 5, 7, Figures 2-8). Minimal and developable surfaces and INS: 5 seeds. JEB: 3
## seeds; Figure 8 clips the strain at 1000 (seed 0, from the same pretrained model as the unclipped seed 0).
if want main; then
  for s in 0 1 2 3 4; do for t in catenoid enneper cone rockerarm bunny; do for o in gn adam lbfgs; do
    go $t $o $s $(budget $t) main
  done; done; done
  for o in gn adam lbfgs; do
    for s in 0 1 2; do go jeb $o $s 1200 main; done
    cp -n $R/jeb/pretrained/seed0.pt $R/jeb/pretrained/seed0_strain_clip1000.pt 2>/dev/null
    go jeb $o 0 1200 main --task-args strain_clip=1000
  done
fi

## text: numbers quoted in the text, seed 0. Section 4.3: GN on the INS with the eikonal weight 0.1 of Adam and LBFGS.
## Section 4.1 and Appendix E: the two Enneper seeds on which Adam fails, with the eikonal term kept on.
if want text; then
  for t in rockerarm bunny; do go $t gn 0 600 eikonal_check --tag _eik0.1 --task-attrs 'eikonal_weights={"gn":0.1}'; done
  for s in 3 4; do go enneper adam $s 1200 eikonal_switchoff --tag _no_switchoff --task-attrs eikonal_off_time=1e9; done
fi

## initialization: Appendix F, Figures 10 and 11 (GN; Enneper: shifted and tilted planes; catenoid: cylinders of other
## radii, the thinnest on two seeds), 300 s
if want initialization; then
  go enneper gn 0 300 init_sweep
  go enneper gn 0 300 init_sweep --task-args offset=0.25
  go enneper gn 0 300 init_sweep --task-args offset=0.5
  go enneper gn 0 300 init_sweep --task-args tilt=15.0
  for r in 0.5 1.0 1.543 1.8; do go catenoid gn 0 300 init_sweep --task-args init_radius=$r pretrain_extent=2.0; done
  go catenoid gn 1 300 init_sweep --task-args init_radius=0.5 pretrain_extent=2.0
fi

## goldschmidt: Appendix F, Figure 12 (GN, catenoid rings at separations h/R from 0.4 to 0.9, from the cylinder), 300 s
if want goldschmidt; then
  for r in 0.4 0.55 0.648 0.7 0.9; do go catenoid gn 0 300 goldschmidt --task-args h_over_R=$r 'init="cylinder"'; done
fi

## sparse: Table 6 (a fraction of the points; error on the held-out rest), seed 0, 600 s
if want sparse; then
  for t in rockerarm bunny; do for o in gn adam lbfgs; do for f in 0.05 0.2; do
    go $t $o 0 600 sparse --task-args subsample_fraction=$f
  done; done; done
fi

## noise: Appendix G, Table 9 and Figure 13 (noisy points and normals), 5 seeds, 600 s
if want noise; then
  for s in 0 1 2 3 4; do for t in rockerarm bunny; do for o in gn adam lbfgs; do for n in 0.0025 0.005 0.01; do
    go $t $o $s 600 noise --task-args noise=$n
  done; done; done; done
fi

## adam: Appendix H, Table 10 (Adam with larger networks, with cosine annealing, with warm restarts, and with a six times
## longer budget, evaluated every 10 s), seed 0
if want adam; then
  for t in rockerarm bunny; do
    go $t adam 0 600 capacity --task-args width=64
    go $t adam 0 600 capacity --task-args width=128
    go $t adam 0 600 capacity --task-args width=256 depth=4
    go $t adam 0 600 capacity --tag _cosine --cosine-decay
    go $t adam 0 600 capacity --tag _restarts --restart-period 1000
    go $t adam 0 3600 adam_3600 --eval-every 10
  done
fi

## baselines: Appendix H, Table 11 (Levenberg-Marquardt, and the hybrids Adam -> LBFGS and Adam -> GN), seed 0
if want baselines; then
  for t in catenoid enneper cone rockerarm bunny jeb; do for o in lm adam_lbfgs adam_gn; do
    go $t $o 0 $(budget $t) main
  done; done
fi

## scaling: Figure 1, cost of one update against p and N (no training; merged into results/scaling/scaling.json)
if want scaling; then
  py -m experiments.scaling
fi

## tables: Tables 3-11 and the numbers in the text, to results/tables.tex (no training)
if want tables; then
  py -m experiments.tables
fi

## figures: paper_figures/ from the finished runs (no training; the renders use the GPU and headless Chrome)
if want figures; then
  py -m experiments.seeds
  for t in catenoid enneper cone rockerarm bunny jeb; do py -m experiments.figures --task $t; done
  ## The interactive scenes of the README (docs/, served by GitHub Pages)
  for t in catenoid enneper cone rockerarm bunny jeb; do for o in adam lbfgs gn; do
    case $t in catenoid | enneper) d=heatmap_$t ;; *) d=$t ;; esac
    s=$(ls $R/$t/main/k3d/{heatmap,surfaces}_$o.html 2>/dev/null | head -1)
    if [ -n "$DRY" ]; then echo "to copy: $s -> docs/k3d_plot_${d}_$o.html"; else cp "$s" docs/k3d_plot_${d}_$o.html; fi
  done; done
  py -m experiments.figures --task jeb --suffix _strain_clip1000 --loss-terms strain
  py -m experiments.figures --task enneper --exp init_sweep --name init_sweep --starts --paper \
    --runs gn_seed0 gn_offset0.25_seed0 gn_offset0.5_seed0 gn_tilt15.0_seed0
  C=_pretrain_extent2.0_seed
  py -m experiments.figures --task catenoid --exp init_sweep --name init_sweep --starts --paper --labels "seed 0" "seed 1" "" "" "" \
    --runs gn_init_radius0.5${C}0 gn_init_radius0.5${C}1 gn_init_radius1.0${C}0 gn_init_radius1.543${C}0 gn_init_radius1.8${C}0
  py -m experiments.figures --task catenoid --exp goldschmidt --name goldschmidt --starts --paper \
    --labels '$h/R = 0.4$' '$h/R = 0.55$' '$h/R = 0.648$' '$h/R = 0.7$' '$h/R = 0.9$' \
    --runs gn_h_over_R0.4_initcylinder_seed0 gn_h_over_R0.55_initcylinder_seed0 gn_h_over_R0.648_initcylinder_seed0 \
    gn_h_over_R0.7_initcylinder_seed0 gn_h_over_R0.9_initcylinder_seed0
  ## Noisy data: per optimizer and noise level the seed with the median Chamfer distance (of seeds 0-4)
  for t in rockerarm bunny; do
    rows=()
    for n in 0.0025 0.005 0.01; do
      rows+=($(python -c "
import json, numpy as np
for o in ['adam', 'lbfgs', 'gn']:
    cd = [json.load(open(f'$R/$t/noise/{o}_noise${n}_seed{s}/evals.json'))['best']['cd'] for s in range(5)]
    print(f'{o}_noise${n}_seed{int(np.argsort(cd)[2])}')" | tr -d '\r') '|')
    done
    py -m experiments.figures --task $t --exp noise --name noise --runs "${rows[@]:0:${#rows[@]}-1}"
  done
  py -m experiments.figures --combine rockerarm/noise/noise bunny/noise/noise --name ins_noise \
    --titles "Rocker arm" Bunny --labels Adam LBFGS GN --row-labels '$\sigma = 0.25\%$' '$\sigma = 0.5\%$' '$\sigma = 1\%$'
  py -m experiments.scaling --plot-only
fi
