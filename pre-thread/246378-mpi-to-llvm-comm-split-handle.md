# #246378: MPIToLLVM: mpi.comm_split loads the new communicator as i32, truncating Open MPI's pointer handle

Filed upstream as [#246378](https://github.com/llvm/llvm-project/issues/246378), "[fuzzer-found][MLIR][MPI] MPIToLLVM: mpi.comm_split loads the new communicator as i32, truncating Open MPI's pointer handle", on 2026-11-26, before the Discourse thread. The issue was closed on 2026-12-12.

Fixed by [#246400](https://github.com/llvm/llvm-project/pull/246400), "[mlir][MPI] Load the communicator from mpi.comm_split with its own type", merged 2026-12-12.

The issue has the full report. The reproducer below is copied from it.

## Reproducer

Any `mpi.comm_split` lowered for Open MPI, e.g. the output of `--convert-shard-to-mpi` for a collective over a subset of grid axes. Run under `mpirun`.
