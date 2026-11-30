# Chapter 7 — Scaling Out: Choosing a Distributed Training Strategy

Companion notebook for Chapter 7. It reproduces the chapter's quantitative results in two kinds of cell: analytical cells that compute the chapter's models live on any machine, and measured cells that report DDP and FSDP runs on two GPUs.

## Notebook

- [`chapter07_companion.ipynb`](chapter07_companion.ipynb)
- [`results/modal_results_2xa10g.txt`](results/modal_results_2xa10g.txt): raw output of the measured runs
- [`results/nvlink_8xh100_2026-11-29/`](results/nvlink_8xh100_2026-11-29/): DDP, ZeRO-2 and FSDP on one 8 x H100 SXM node (Table 7.9)
- [`results/allreduce_repeats_8xh100_2026-11-29.json`](results/allreduce_repeats_8xh100_2026-11-29.json): all-reduce sweep, three repeats, with NCCL's algorithm choice

## What you compute and measure

1. The memory wall: model-state bytes per parameter for each training regime, and when a model stops fitting on one GPU.
2. Communication cost: ring all-reduce against a parameter server, using the α–β cost model.
3. Pipeline bubble fraction against the number of microbatches.
4. Tensor parallelism: a numerical check that Megatron's column-then-row split of the MLP gives the same result as the unsplit layer.
5. Mixture-of-experts routing: load imbalance and capacity dropping under a biased gate.
6. Measured DDP scaling on two GPUs, for a communication-bound and a compute-heavier model.
7. Measured FSDP peak memory against the modeled 16/N bytes-per-parameter floor, with and without activation checkpointing.

## Hardware

The measured cells were run on **two NVIDIA A10G GPUs (24 GB each, PCIe, no NVLink)** on Modal. The analytical cells run on CPU. Table 7.9 and the repeated all-reduce sweep were run with `strategies_train.py` and `allreduce_sweep.py` on one GPU cluster node with **8 NVIDIA H100 80GB HBM3 SXM GPUs** connected through NVSwitch (PyTorch 2.14.1, NCCL 2.30.7, 29 November 2026); both need 8 GPUs and `torchrun --nproc_per_node 8`. On an NVLink node the DDP scaling numbers are higher; the chapter explains why the interconnect sets the ceiling.

## Versions

Tested stack for Chapters 1–5 and 7: Python 3.11, PyTorch 2.14.1 (CUDA 13.0). FSDP2 (`torch.distributed.fsdp.fully_shard`) needs PyTorch 2.6 or later.

## Run it

The analytical cells run anywhere, including a CPU laptop or a Colab CPU runtime. They import the chapter's helper modules (`mem_wall`, `comm_cost`, `bubble`, `tp_mlp`, `moe_routing`), which must sit next to the notebook.

The measured cells need at least two GPUs. The notebook gives the exact `torchrun` commands for `ddp_train.py` and `fsdp_train.py`, and a Modal entry point (`modal_run.py`) that runs both studies on a two-GPU container.

## Files

| File | What it does |
|---|---|
| `mem_wall.py` | Bytes per parameter for four training regimes; replicated and sharded model state; minimum GPU count |
| `comm_cost.py` | Ring all-reduce and parameter-server volume, alpha-beta time, bus bandwidth |
| `bubble.py` | Pipeline bubble fraction (plain and interleaved 1F1B) and the microbatches needed for a target |
| `tp_mlp.py` | Megatron column-then-row split of the MLP, checked against the unsplit layer |
| `moe_routing.py` | Top-1 routing, per-expert load and capacity-factor dropping |
| `ddp_train.py` | DDP scaling study (throughput, peak memory, gradient check across ranks) |
| `fsdp_train.py` | FSDP2 peak memory against the 16/N floor, with and without activation checkpointing |
| `modal_run.py` | Runs the analytics and both studies on a two-GPU Modal container and writes `modal_results.txt` |
| `strategies_train.py` | DDP, ZeRO-2 (FSDP2, `reshard_after_forward=False`) and FSDP on Llama-3.2-1B and -3B architectures: step time, MFU, peak memory, NCCL and exposed communication time (Table 7.9) |
| `allreduce_sweep.py` | All-reduce bus bandwidth from 1 MiB to 1 GiB with NCCL's algorithm choice logged, default and forced Ring or NVLS |

The analytical modules need only PyTorch and NumPy and run on CPU. Measured numbers vary with the GPU, the interconnect and the host; the recorded run is in `results/modal_results_2xa10g.txt`.

## Online resources

The print chapter refers to the material below.

- Knowledge check answers: [`knowledge_check_solutions.md`](knowledge_check_solutions.md).
- The full results of the 8 x H100 runs (Llama-3.2-1B and -3B, NCCL kernel time, repeat ranges) and the all-reduce algorithm choice by message size: [`online_resources.md`](online_resources.md).
- The list of the book's 51 Performance Engineering Principles, with the chapter that states each one:
  [`docs/principles.md`](../docs/principles.md).

### PyTorch API history for DeviceMesh and fully_shard

The tensor-parallel and sharded-data-parallel APIs used in Chapter 7 reached their current form over several
releases: DeviceMesh arrived as a beta feature in PyTorch 2.2, and the per-module `fully_shard` API is importable from
`torch.distributed.fsdp` from PyTorch 2.6 onward (in 2.4 and 2.5 it was a prototype under
`torch.distributed._composable.fsdp`). On an older release the imports fail or only the older
`FullyShardedDataParallel` wrapper exists, and the code needs adjusting. The chapter was tested with PyTorch 2.14.1.

### NVLink bandwidth by GPU generation

NVIDIA lists 900 GB/s of bidirectional NVLink bandwidth per GPU for H100 (fourth-generation NVLink), 1.8 TB/s for
Blackwell, and 3.6 TB/s for Rubin (NVIDIA, "NVLink and NVSwitch", https://www.nvidia.com/en-us/data-center/nvlink/).
Check the NVIDIA page for the current generation.
