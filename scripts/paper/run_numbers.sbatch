#!/bin/bash
#SBATCH --job-name=papernum
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/home/ja396977/cap6411/paper/v2/logs/%x_%j.out
#SBATCH --error=/home/ja396977/cap6411/paper/v2/logs/%x_%j.err
# R0/R1/R3 for the paper: audit + figures + lookups. Submit: sbatch ~/cap6411/paper/v2/run_numbers.sbatch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
V=/home/ja396977/cap6411/paper/v2; B=/home/ja396977/cap6411_b3; PY=/home/ja396977/.venvs/slides/bin/python
mkdir -p $V/numbers $V/figs $V/lookups
$PY -I $B/analysis/paper_numbers.py $V/numbers
$PY -I $B/analysis/paper_figs.py $V/numbers $V/figs
Z=/home/zhyw86/WorkSpace/cap6411
{
  echo "== R1h: git history of scene sets / ScanNet-50 extraction"
  for r in $B /home/ja396977/cap6411_repo $Z/protocol_clone; do
    [ -d $r/.git ] || continue; echo "-- $r"
    git -C $r log --format='%h %an %ad %s' --date=short -- protocol/scene_sets 'kmq_study/*' 'scripts/*extract*' '*scannet50*' 2>/dev/null | head -30
  done
  echo "-- extraction scripts anywhere in clones:"; find $B $Z/protocol_clone /home/ja396977/cap6411_repo -maxdepth 3 -iname '*extract*' -o -maxdepth 3 -iname '*prepare*scannet*' 2>/dev/null
  echo "-- frame folders (owner, date) for the 50 scenes:"; ls -ld --time-style=+%F $Z/dataset/scannet/process_scannet/scene00{00,10,13,29}_* 2>/dev/null | head
  echo; echo "== R1h: compact/ status"; for r in $B $Z/protocol_clone /home/ja396977/cap6411_repo; do ls -d $r/compact* 2>/dev/null && git -C $r log --format='%h %an %ad %s' --date=short -- 'compact*' | head; done
  echo; echo "== R1e: max-frames sweep: script, settings, results"
  ls -la $B/tools/max_frames_sweep.py; sed -n 1,40p $B/tools/max_frames_sweep.py
  for r in $Z $B /home/ja396977/cap6411_repo /home/ja396977/cap6411; do find $r -maxdepth 4 \( -iname '*max_frame*' -o -iname '*maxframe*' -o -iname '*feas*' -o -iname '*sweep*' \) 2>/dev/null | grep -v '/\.git/' | head -20; done
  echo "-- grep 265/266/355/356/387/406 in Zilzil's tables/logs:"; grep -rIl -E '\b(265|266)\b' $Z/protocol_clone/results/*.md $Z/protocol_clone/*.md $Z/protocol_clone/kmq_study 2>/dev/null | head
  for d in $Z/protocol_clone/results/rtx6000/zhy_v03_feas_*; do echo "-- $d"; cat $d/run_config_*.json 2>/dev/null | tr '\n' ' ' | cut -c1-600; echo; find $d -name memory.json | head -3 | xargs -r -I{} sh -c 'echo {}; head -c 400 {}; echo'; done
  echo; echo "== R1f: A100 VGGT 26.6/40.1/73.9"; grep -rIn -E '26\.6|40\.1|73\.9' $B/results/a100_ref $Z/protocol_clone/results/a100_ref $B/protocol/PROTOCOL.md /home/ja396977/cap6411/slides/SLIDES_CONTEXT.md /home/ja396977/cap6411_repo/SLIDES_CONTEXT.md 2>/dev/null | head -20
  for r in $B/results/a100_ref $Z/protocol_clone/results/a100_ref; do for d in $r/*; do [ -d $d ] || continue; for m in $(find $d -name memory.json | head -6); do echo "$m $(tr -d '\n' < $m | cut -c1-260)"; done; done; done
} > $V/lookups/lookups.txt 2>&1
echo done
