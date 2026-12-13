# MLIR shard and MPI bug reports

Bugs in MLIR's shard dialect passes and in the MPI lowering, found while testing shard pipelines with a research tool I am working on. The passes are sharding-propagation, shard-partition, shard-simplify, convert-shard-to-mpi and MPI-to-LLVM. Discussion: https://discourse.llvm.org/t/reporting-about-25-bugs-in-mlirs-shard-partitioning-and-mpi-lowering/93025

The IDs are the ones from the first post of that thread. W1 to W9 give wrong results at run time, C1 to C12 are crashes and assertion failures, and V1 to V5 produce invalid IR. Each report file is named after its ID with a short description, for example `W1-partition-linalg-index-local.md`.

## Criteria

These are the criteria proposed in the thread:

(a) The pass is part of the usual shard pipeline (propagation, partitioning, simplification, shard to MPI and MPI to LLVM), and the input is valid IR of a kind the dialect's docs or tests already use. (b) The failure is unambiguous, such as a wrong result under MPI, a crash or IR that fails to verify. (c) The input could come from real use, for example linalg or TOSA from a frontend with sharding annotations, or the output of sharding-propagation itself.

## Contents

- [tier1-wrong-code/](tier1-wrong-code/README.md): W1 to W9, the wrong-code findings. All nine are filed upstream, and the issues have the full reports.
- [tier2-crashes/](tier2-crashes/README.md): C4, C7, C8 and C9, crashes on common ops. C4, C7 and C8 are filed. C9 is not filed yet and has its full report here.
- [listed-only/](listed-only/README.md): C1 to C3, C5, C6, C10 to C12 and V1 to V5, with a full report each. These are not filed and stay listed here until someone asks for them.
- [pre-thread/](pre-thread/README.md): the nine issues and four pull requests filed on 2026-11-26, before the thread. All four pull requests are merged.
- [STATUS.md](STATUS.md): one table with every ID and every issue filed before the thread, with the upstream issue, any fix and the state. Last checked 2026-12-13 on llvm-project main `f51b0d39e33`.

The findings were made on llvm-project main `f95203a` (2026-11-16) built with assertions. The filed ones were re-run on main `8d98de81c` (2026-12-03) before filing. The unfiled ones have not been re-checked on current main.
