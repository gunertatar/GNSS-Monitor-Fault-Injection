# Fault injection of an INT8 GNSS spoofing monitor on FPGA accelerators

Code, hardware build scripts and result summaries for the paper

> G. Tatar, *Single-bit upsets at the operating point: decision-level fault injection of an INT8 GNSS
> spoofing monitor on a vendor DPU and a custom HLS accelerator*, submitted to Microelectronics Reliability.

The study injects single-bit upsets into a small convolutional spoofing monitor and judges every fault by
what it does to the monitor's decisions at a fixed false-alarm rate (1e-3 and 1e-2): masked, tolerable
output change, false alarm, missed detection, hang or system reset. Three targets are covered:

| Target | Where | How |
|---|---|---|
| Parameter memory, custom HLS kernel (W8A16) | host + PYNQ-Z1 | every bit of all 83 780 parameter bits, nine networks, on bit-exact integer models; a 292-fault sample replayed on the board |
| Configuration memory (CRAM) | PYNQ-Z1 (XC7Z020) and Kria KV260 (XCK26) | statistical fault injection (Leveugle et al., e = 1 %, 95 %) with the AMD SEM IP |
| Parameter memory, vendor DPU (W8A8) | Kria KV260, DPUCZDX8G B4096 | bits of the compiled parameter block, injected on the board through the VART runtime |

No radiation beam was used, so the results are conditional probabilities per upset, not failure rates.

## Layout

```
monitor/      the monitor: dataset windows, training, integer (INT8) model and HLS export
host/         exhaustive parameter-memory fault injection on the host (numpy, and a GPU path for the convolutions)
hls/          Vitis HLS kernel (gnss_monitor_v5b.cpp) and the selectively duplicated variant (gnss_monitor_v6dmr.cpp)
hw/           Vivado block designs: PYNQ-Z1 + SEM 4.1, PYNQ-Z1 + duplicated kernel, KV260 + SEM UltraScale+ 3.1
pynq_z1/      board scripts (PYNQ 3.0.1): baseline, parameter-fault replay, CRAM injection, protection cost, power
kv260/sem/    KV260 CRAM injection under PetaLinux 2022.2 (board runner, SEM driver, PC-side guard, JTAG scripts)
kv260/dpu/    DPU parameter-fault tool (C++/VART) and its preparation and analysis scripts
kv260/power/  INA260 power sampling on the KV260
results/      summaries behind every table of the paper (JSON / text)
figures/      scripts that drew the result figures and wrote the result tables; they were run in the author's
              working folder (experiments/, paper/), and the files they read are under results/ here
```

## Data

The monitor is trained and evaluated on the processed outputs of the Texas Spoofing Test Battery (TEXBAT),
Radionavigation Laboratory, The University of Texas at Austin. TEXBAT is not redistributed here; it has to
be obtained from its authors. `monitor/texbat_io.py` reads the published files, and
`monitor/03_build_dataset.py` builds the windows. Paths are set with environment variables:

| Variable | Meaning |
|---|---|
| `GNSS_ROOT` | folder whose `results/` holds the dataset files written by the monitor pipeline |
| `DPU_DATA` | folder with the DPU windows, labels and compiled model (`kv260/dpu`) |
| `KV260_IP`, `PYNQ_IP` | board addresses for the PC-side scripts (key-based SSH as root) |

## Tools

Python 3.8+ with numpy, scipy and PyTorch (host); Vitis HLS / Vivado 2022.1; PYNQ 3.0.1 on the PYNQ-Z1;
PetaLinux 2022.2 with Vitis AI 3.0 (VART, XIR) and the B4096 DPU on the KV260; xsct for the JTAG recovery
scripts.

## Notes on the KV260 SEM set-up

Running the SEM UltraScale+ controller from Linux on the KV260 needed several steps that are not in the
vendor documents; they are written out in the comments of `kv260/sem/`:

* the device-tree overlay must set `config-afi <14 0xa00>` for a 128-bit HPM0/HPM1 (`0x0` means 32 bit, and
  writes above the first word then vanish);
* the CSU `pcap_ctrl` register and the PL clock register are secure-only from Linux and are written over JTAG
  (`jtag_icap_clk.tcl`);
* the monitor UART of the SEM must be written one character at a time while its TX FIFO is empty, otherwise
  the AXI UART Lite answers SLVERR and the A53 takes an asynchronous SError;
* injections go through the 44-bit command port, not through the UART;
* an injection counts only when the controller reports the repair of the injected address; when it does not,
  a sentinel injection checks whether the controller still works before the result is accepted.

## Licence

MIT, see `LICENSE`.
