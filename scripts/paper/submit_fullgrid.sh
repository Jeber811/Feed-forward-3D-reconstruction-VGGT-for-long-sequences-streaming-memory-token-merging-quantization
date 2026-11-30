#!/bin/bash
# FULL GRID on all 50 cohort scenes, N=500, RTX 6000 (Jake, Sat Nov 28 ~1 PM; deadline for results Mon 12 PM).
# Order = paper value first (the queue runs roughly in submission order):
#   1. B2 timing runs (K, Q, KQ, MQ, KM, KMQ; scene0000_00, 3 repeats)     -> F-speed with real VGGT* timings
#   2. pi3 10 GiB Q, M, KM, MQ on 50 (none/K/KQ/KMQ already: jake_v04_g50_b1_b10_*) + KMQp on the 40 non-grid
#   3. B2 K, Q, KQ on the 40 non-grid scenes (grid10 = Zilzil v0.3; MQ/KM/KMQ/KMp/KMQp via submit_g50_b2.sh)
#   4. pi3 6 GiB Q, KQ, MQ, KMQ on 50
#   5. pi3 16 GiB none, K, Q, KQ, M, KM, MQ, KMQ on 50
# pi3 runs all 50 scenes on rtx6000 (not 40 + V100 grid10) so the 50-scene table is one tier; the 10 grid scenes
# double as a V100-vs-RTX cross-check. Estimate ~68 GPU-h. Run: bash ~/cap6411/paper/v2/submit_fullgrid.sh
B=/home/ja396977/cap6411_b3; cd $B; mkdir -p logs
source protocol/protocol.env >/dev/null 2>&1
SS=$FINAL_SCENE_SET_DIR; ALL=$SS/scannet50_v03_N500.txt
REST=$(grep -vxF -f $SS/scannet50_v03_grid10_N500.txt $ALL)
M="--merging 0 --merge_ratio 0.9"
sub() {  # name model harness_args extra_env scenes
  local id; id=$(sbatch --parsable --qos=short --requeue --time=03:00:00 $GPU_FINAL \
    --export=ALL,TIER=rtx6000,NS=500,MODEL=$2,NAME=$1,HARNESS_ARGS="$3",SCENES="$5",EXTRA_ENV="$4" \
    protocol/run_protocol.sbatch 2>&1) ; echo "$1 $id"
}
split() {  # list-file-or-text per_job -> prints one space-joined scene group per line
  echo "$1" | xargs -n "$2" echo
}
# 1. B2 timing
declare -A B2=( [K]="vggt_chunk||CH_SIZE=100 CH_OVERLAP=5 CH_KF=5"
                [Q]="vggt_chunk||CH_SIZE=100 CH_OVERLAP=10 CH_KF=0 CAP_WEIGHTS=int8"
                [KQ]="vggt_chunk||CH_SIZE=100 CH_OVERLAP=5 CH_KF=5 CAP_WEIGHTS=int8"
                [MQ]="fastvggt_chunk|$M|CH_SIZE=100 CH_OVERLAP=10 CH_KF=0 CAP_WEIGHTS=int8"
                [KM]="fastvggt_chunk|$M|CH_SIZE=100 CH_OVERLAP=5 CH_KF=5"
                [KMQ]="fastvggt_chunk|$M|CH_SIZE=100 CH_OVERLAP=5 CH_KF=5 CAP_WEIGHTS=int8" )
for v in K Q KQ MQ KM KMQ; do
  IFS='|' read -r mo ha ee <<< "${B2[$v]}"
  sub jake_v04_b2_${v}_N500_timing $mo "$ha" "$ee CAP_TIMING_REPEATS=3" scene0000_00
done
# pi3 settings (README table); value = "extra_env|scenes_per_job"
declare -A P=(
  [b10_Q]="CH_SIZE=180 CH_OVERLAP=45 CH_KF=0 CAP_WEIGHTS=int8|10"
  [b10_M]="CH_SIZE=105 CH_OVERLAP=27 CH_KF=0 CAP_MERGE=0|25"
  [b10_KM]="CH_SIZE=105 CH_OVERLAP=16 CH_KF=11 CAP_MERGE=0|25"
  [b10_MQ]="CH_SIZE=180 CH_OVERLAP=45 CH_KF=0 CAP_WEIGHTS=int8 CAP_MERGE=0|25"
  [b6_Q]="CH_SIZE=80 CH_OVERLAP=20 CH_KF=0 CAP_WEIGHTS=int8|25"
  [b6_KQ]="CH_SIZE=80 CH_OVERLAP=12 CH_KF=8 CAP_WEIGHTS=int8|25"
  [b6_MQ]="CH_SIZE=80 CH_OVERLAP=20 CH_KF=0 CAP_WEIGHTS=int8 CAP_MERGE=0|25"
  [b6_KMQ]="CH_SIZE=80 CH_OVERLAP=12 CH_KF=8 CAP_WEIGHTS=int8 CAP_MERGE=0|25"
  [b16_none]="CH_SIZE=240 CH_OVERLAP=59 CH_KF=0|10"
  [b16_K]="CH_SIZE=240 CH_OVERLAP=35 CH_KF=24|10"
  [b16_Q]="CH_SIZE=300 CH_OVERLAP=75 CH_KF=0 CAP_WEIGHTS=int8|10"
  [b16_KQ]="CH_SIZE=300 CH_OVERLAP=45 CH_KF=30 CAP_WEIGHTS=int8|10"
  [b16_M]="CH_SIZE=240 CH_OVERLAP=59 CH_KF=0 CAP_MERGE=0|25"
  [b16_KM]="CH_SIZE=240 CH_OVERLAP=35 CH_KF=24 CAP_MERGE=0|25"
  [b16_MQ]="CH_SIZE=300 CH_OVERLAP=75 CH_KF=0 CAP_WEIGHTS=int8 CAP_MERGE=0|25"
  [b16_KMQ]="CH_SIZE=300 CH_OVERLAP=45 CH_KF=30 CAP_WEIGHTS=int8 CAP_MERGE=0|25" )
pi3() {  # key
  IFS='|' read -r ee per <<< "${P[$1]}"; local k=1
  while read -r S; do sub jake_v04_g50_b1_$1_p$k pi3_chunk "" "$ee" "$S"; k=$((k+1)); done < <(split "$(cat $ALL)" $per)
}
# 2. pi3 10 GiB + KMQp control on the 40 non-grid scenes
for k in b10_Q b10_M b10_KM b10_MQ; do pi3 $k; done
k=1; while read -r S; do
  sub jake_v04_g50_r5_pi3_b10_KMQp_p$k pi3_chunk "" "CH_SIZE=180 CH_OVERLAP=27 CH_KF=18 CAP_WEIGHTS=int8 CAP_MERGE=0 CAP_MERGE_PROTECT_MEM=1" "$S"; k=$((k+1))
done < <(split "$REST" 20)
# 3. B2 K, Q, KQ on the 40 non-grid scenes
for v in K Q KQ; do
  IFS='|' read -r mo ha ee <<< "${B2[$v]}"; k=1
  while read -r S; do sub jake_v04_g50_b2_${v}_N500_p$k $mo "$ha" "$ee" "$S"; k=$((k+1)); done < <(split "$REST" 20)
done
# 4. pi3 6 GiB, 5. pi3 16 GiB
for k in b6_Q b6_KQ b6_MQ b6_KMQ b16_none b16_K b16_Q b16_KQ b16_M b16_KM b16_MQ b16_KMQ; do pi3 $k; done
