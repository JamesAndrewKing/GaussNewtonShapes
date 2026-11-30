#!/bin/bash
## The eikonal weight sweeps behind the task defaults (Appendix E): each optimizer on each task with the weights
## 1, 0.1, 0.01, 0.001, 0.0001, seed 0, ranked by the Chamfer distance of the best model. The weight that was chosen is the
## main run of experiments/reproduce.sh and is not repeated here. Run from the repository root:
##
##     bash experiments/sweeps.sh            # all sweeps (about 18 hours of training time, plus evaluation)
##     DRY=1 bash experiments/sweeps.sh      # list what is not done yet
##     python -m experiments.tables --sweeps # the Chamfer distances of all weights
##
## Adam, GN and LM on the minimal and developable surfaces at the main budget (1200 s); LBFGS there at 300 s with the
## strong-Wolfe line search; all four optimizers on the INS at the main budget (600 s). The JEB was not swept (weight 1).
## LM uses the eikonal weight of GN (BASE_OPT in run.py), so its runs override the GN entry.

cd "$(dirname "$0")/.."
R=experiments/results

go() {  ## task opt weight budget exp tag
  local t=$1 o=$2 w=$3 b=$4 e=$5 name=$2$6$3_seed0 k=$(key $2)
  if [ -f $R/$t/$e/$name/evals.json ]; then echo "skip $t/$e/$name"; return; fi
  if [ -n "$DRY" ]; then echo "to run: $t/$e/$name"; return; fi
  mkdir -p $R/$t/$e
  echo "$(date +%H:%M) $t/$e/$name"
  python -m experiments.run --task $t --opt $o --seed 0 --budget $b --exp $e --tag $6$w \
    --task-attrs "eikonal_weights={\"$k\":$w}" > $R/$t/$e/$name.log 2>&1 || echo "FAILED $t/$e/$name"
}
key() {  ## the optimizer whose eikonal weight is used
  case $1 in lm) echo gn ;; *) echo $1 ;; esac
}
chosen() {  ## the task's default eikonal weight of the optimizer
  python -c "from experiments.tasks import TASKS; print(TASKS['$1'].eikonal_weights['$(key $2)'])" | tr -d '\r'
}

for t in catenoid enneper cone rockerarm bunny; do
  for o in adam gn lbfgs lm; do
    c=$(chosen $t $o)
    for w in 1 0.1 0.01 0.001 0.0001; do
      awk "BEGIN { exit !($w == $c) }" && continue
      case $t/$o in
        rockerarm/* | bunny/*) go $t $o $w 600 eikonal_check _eik ;;
        */lbfgs) go $t $o $w 300 lbfgs_sweep _wolfe_eik ;;
        *) go $t $o $w 1200 eikonal_sweep _eik ;;
      esac
    done
  done
done
