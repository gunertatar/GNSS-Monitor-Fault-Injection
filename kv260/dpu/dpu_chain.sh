#!/bin/sh
# Board side, KV260 with the DPU overlay (kv260-benchmark-b4096) loaded. Runs the fault-free and occupancy passes
# of the DPU parameter-fault experiment; each step writes <dir>/outputs.bin and <dir>/done.bin (resumable).
cd /root/dpufi
X=gnss_dpu.xmodel; W=/home/root/gnss/dpu/test_ds2_windows.bin; T=trainclean_ds2_windows.bin
mkdir -p check full train occ
echo "start $(date)" > chain.log
./dpu_fi $X $W idx.bin check_faults.txt check 4 >> chain.log 2>&1 || { echo "CHAIN_FAIL 1 $(date)" >> chain.log; exit 1; }
./dpu_fi $X $W idx_full.bin none.txt full 4 >> chain.log 2>&1 || { echo "CHAIN_FAIL 2 $(date)" >> chain.log; exit 2; }
./dpu_fi $X $T idx_train.bin none.txt train 4 >> chain.log 2>&1 || { echo "CHAIN_FAIL 3 $(date)" >> chain.log; exit 3; }
./dpu_fi $X $W idx.bin occupancy_faults.txt occ 4 >> chain.log 2>&1 || { echo "CHAIN_FAIL 4 $(date)" >> chain.log; exit 4; }
echo "CHAIN_DONE $(date)" >> chain.log
