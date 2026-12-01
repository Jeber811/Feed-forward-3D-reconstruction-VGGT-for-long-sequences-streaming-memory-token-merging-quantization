#!/bin/bash
#SBATCH --job-name=packfinal2
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --exclude=c4-3
#SBATCH --output=/home/ja396977/cap6411/paper/v2/logs/%x_%j.out
#SBATCH --error=/home/ja396977/cap6411/paper/v2/logs/%x_%j.err
# Final revision (Jake's 62 comments): copy the figs_v3 figures into final/fig and zip final/ for Overleaf.
V=/home/ja396977/cap6411/paper/v2; PY=/home/ja396977/.venvs/slides/bin/python
for f in F_len F_speed F_scenes F_traj F_strip; do
  cp -p $V/figs_v3/$f.pdf $V/final/fig/ && echo "copied $f.pdf" || echo "MISSING $f.pdf"
done
rm -f $V/final_overleaf.zip
cd $V/final && $PY -c "import zipfile,os
z=zipfile.ZipFile('../final_overleaf.zip','w',zipfile.ZIP_DEFLATED)
for r,_,fs in os.walk('.'):
    for f in fs: z.write(os.path.join(r,f), os.path.relpath(os.path.join(r,f),'.'))
z.close()"
ls -la $V/final_overleaf.zip; md5sum $V/final/main.tex $V/final/main.bib $V/final/sec/*.tex $V/final/fig/pipeline.tex $V/final/fig/F_*.pdf
