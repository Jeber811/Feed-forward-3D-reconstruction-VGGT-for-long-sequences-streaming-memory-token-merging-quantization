#!/bin/bash
# Targeted 50-scene extension (Sat Nov 28): B2 grid rows MQ, KM, KMQ + R5 protected KMp, KMQp at N=500 on the 40
# cohort scenes NOT in grid10 (grid10 already done), and R6 VGGT* chunk N=300 on all 50. Code: ~/cap6411_b3 @HEAD.
# Run from login2:  bash ~/cap6411/paper/v2/submit_g50_b2.sh   (25 sbatch calls, one at a time)
set -e
B=/home/ja396977/cap6411_b3; cd $B; mkdir -p logs
source protocol/protocol.env >/dev/null 2>&1
SS=$FINAL_SCENE_SET_DIR
REST=$(grep -vxF -f $SS/scannet50_v03_grid10_N500.txt $SS/scannet50_v03_N500.txt)
[ "$(echo "$REST" | wc -l)" = 40 ] || { echo "expected 40 non-grid scenes"; exit 1; }
M="--merging 0 --merge_ratio 0.9"
declare -A ENV=( [MQ]="CH_SIZE=100 CH_OVERLAP=10 CH_KF=0 CAP_WEIGHTS=int8"
                 [KM]="CH_SIZE=100 CH_OVERLAP=5 CH_KF=5"
                 [KMQ]="CH_SIZE=100 CH_OVERLAP=5 CH_KF=5 CAP_WEIGHTS=int8"
                 [KMp]="CH_SIZE=100 CH_OVERLAP=5 CH_KF=5 CAP_MERGE_PROTECT_MEM=1"
                 [KMQp]="CH_SIZE=100 CH_OVERLAP=5 CH_KF=5 CAP_MERGE_PROTECT_MEM=1 CAP_WEIGHTS=int8" )
sub() {  # name model ns harness_args extra_env scenes
  sbatch --parsable --qos=short --requeue --time=03:00:00 $GPU_FINAL \
    --export=ALL,TIER=rtx6000,NS=$3,MODEL=$2,NAME=$1,HARNESS_ARGS="$4",SCENES="$6",EXTRA_ENV="$5" protocol/run_protocol.sbatch
}
for v in MQ KM KMQ KMp KMQp; do
  for p in 1 2 3 4; do
    S=$(echo "$REST" | sed -n "$(( (p-1)*10+1 )),$(( p*10 ))p" | tr '\n' ' ')
    echo "jake_v04_g50_b2_${v}_N500_p$p $(sub jake_v04_g50_b2_${v}_N500_p$p fastvggt_chunk 500 "$M" "${ENV[$v]}" "$S")"
  done
done
for p in 1 2 3 4 5; do
  S=$(sed -n "$(( (p-1)*10+1 )),$(( p*10 ))p" $SS/scannet50_v03_N300.txt | tr '\n' ' ')
  echo "jake_v04_r6_b2_chunk_N300_p$p $(sub jake_v04_r6_b2_chunk_N300_p$p vggt_chunk 300 "" "CH_SIZE=100 CH_OVERLAP=10 CH_KF=0" "$S")"
done
