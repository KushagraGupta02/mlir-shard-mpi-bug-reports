# #246376: MPIToLLVM (Open MPI): reduction ops lowered to nonexistent symbols ompi_mpi_max etc.

Filed upstream as [#246376](https://github.com/llvm/llvm-project/issues/246376), "[fuzzer-found][MLIR][MPI] MPIToLLVM (Open MPI): reduction ops lowered to nonexistent symbols ompi_mpi_max etc.", on 2026-11-26, before the Discourse thread. The issue was closed on 2026-12-11.

Fixed by [#246399](https://github.com/llvm/llvm-project/pull/246399), "[mlir][MPI] Use Open MPI's symbol names for predefined reduction ops", merged 2026-12-11.

The issue has the full report. The reproducer below is copied from it.

## Reproducer

Any `mpi.allreduce` lowered with `module attributes {dlti.map = #dlti.map<"MPI:Implementation" = "OpenMPI">}`, e.g. the output of `--convert-shard-to-mpi` on a partitioned `max` reduction, then `--convert-to-llvm`, `mlir-translate --mlir-to-llvmir`, linked with `mpicc`.
