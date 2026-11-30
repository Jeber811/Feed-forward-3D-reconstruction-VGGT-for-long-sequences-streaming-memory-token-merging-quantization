#!/bin/bash
#SBATCH --job-name=finalfigs
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --exclude=c4-3
#SBATCH --output=/home/ja396977/cap6411/paper/v2/logs/%x_%j.out
#SBATCH --error=/home/ja396977/cap6411/paper/v2/logs/%x_%j.err
# Final pass: numbers (+ g50_per_scene.json, 50-scene F_speed) -> F_len/F_drift/F_speed -> F_scenes/F_traj
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
V=/home/ja396977/cap6411/paper/v2; B=/home/ja396977/cap6411_b3; PY=/home/ja396977/.venvs/slides/bin/python
mkdir -p $V/numbers_final $V/figs_final
$PY -I $B/analysis/paper_numbers.py $V/numbers_final
$PY -I $B/analysis/paper_figs.py $V/numbers_final $V/figs_final
$PY -I $B/analysis/paper_figs2.py $V/numbers_final $V/figs_final
echo done
