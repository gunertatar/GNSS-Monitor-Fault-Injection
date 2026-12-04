KV260, DPU overlay (kv260-benchmark-b4096), 04/12/2026, board otherwise idle.
Throughput: ./dpu_fi gnss_dpu.xmodel test_ds2_windows.bin idx_full.bin none4.txt tp4 4
  -> 4 faults x 124897 windows in 82.8 s = 6034 windows/s (4 threads, one window per call); same command as power_cmd_dpu.txt
  -> all 4 output rows identical to each other and to full/outputs.bin
  single thread (chain.log, 'full' step): 124897 windows in 23.1 s = 5407 windows/s
  board power during this command (power_cmd_dpu.txt mean): 5.704 W -> 945 uJ per window
Runner creation: ./dpu_fi ... idx_one.bin none20.txt rt1 1 (20 runners, 1 window each)
  -> per runner incl. one window: min 30.6 ms, median 33.1 ms, max 46.6 ms (runner_times.bin, float64 s)
