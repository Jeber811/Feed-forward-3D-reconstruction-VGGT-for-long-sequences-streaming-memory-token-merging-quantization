#!/bin/bash
#SBATCH --job-name=figs3
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --exclude=c4-3
#SBATCH --output=/home/ja396977/cap6411/paper/v2/logs/%x_%j.out
#SBATCH --error=/home/ja396977/cap6411/paper/v2/logs/%x_%j.err
# Final-revision figures (Jake's Nov 30 comments): F_speed redrawn, F_len relabelled (paper_figs3.py),
# F_scenes + F_traj + F_strip (one-scene ScanNet strip for Fig. 5) (paper_figs2.py). All from numbers_final.
V=/home/ja396977/cap6411/paper/v2; PY=/home/ja396977/.venvs/slides/bin/python
cd /home/ja396977/cap6411_b3 || exit 1
$PY -I analysis/paper_figs3.py $V/numbers_final $V/figs_v3 || exit 1
$PY -I analysis/paper_figs2.py $V/numbers_final $V/figs_v3 || exit 1
ls -la $V/figs_v3
