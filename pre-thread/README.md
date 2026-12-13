# Filed before the thread

These nine issues and four pull requests were filed on 2026-11-26, before the Discourse thread started. They have no W, C or V ID, so the issue number is the ID here. The state was last checked on 2026-12-13.

## Issues

| ID | Title | Report | Upstream issue | Fix | State |
|---|---|---|---|---|---|
| #246375 | shard-partition aborts on inputs without tensor ops: missing dependentDialects | [246375-partition-missing-dependent-dialects.md](246375-partition-missing-dependent-dialects.md) | [#246375](https://github.com/llvm/llvm-project/issues/246375) | [#246398](https://github.com/llvm/llvm-project/pull/246398), merged 2026-12-10 | closed 2026-12-10 |
| #246376 | MPIToLLVM (Open MPI): reduction ops lowered to nonexistent symbols ompi_mpi_max etc. | [246376-mpi-to-llvm-openmpi-op-symbols.md](246376-mpi-to-llvm-openmpi-op-symbols.md) | [#246376](https://github.com/llvm/llvm-project/issues/246376) | [#246399](https://github.com/llvm/llvm-project/pull/246399), merged 2026-12-11 | closed 2026-12-11 |
| #246378 | MPIToLLVM: mpi.comm_split loads the new communicator as i32, truncating Open MPI's pointer handle | [246378-mpi-to-llvm-comm-split-handle.md](246378-mpi-to-llvm-comm-split-handle.md) | [#246378](https://github.com/llvm/llvm-project/issues/246378) | [#246400](https://github.com/llvm/llvm-project/pull/246400), merged 2026-12-12 | closed 2026-12-12 |
| #246379 | shard-partition: moving the last split axis to another dimension produces the wrong device order | [246379-partition-move-last-split-axis-order.md](246379-partition-move-last-split-axis-order.md) | [#246379](https://github.com/llvm/llvm-project/issues/246379) | none | open |
| #246380 | shard-partition: resharding column blocks to row blocks gathers blocks of different rows | [246380-partition-column-to-row-blocks.md](246380-partition-column-to-row-blocks.md) | [#246380](https://github.com/llvm/llvm-project/issues/246380) | none | open |
| #246381 | unsigned max/min reductions are partitioned into signed MPI_MAX/MPI_MIN | [246381-unsigned-max-min-reductions.md](246381-unsigned-max-min-reductions.md) | [#246381](https://github.com/llvm/llvm-project/issues/246381) | none | open |
| #246382 | convert-shard-to-mpi ignores the order of grid_axes when they cover the whole grid | [246382-shard-to-mpi-grid-axes-order.md](246382-shard-to-mpi-grid-axes-order.md) | [#246382](https://github.com/llvm/llvm-project/issues/246382) | none | open |
| #246383 | arith.maximumf/minimumf reductions are partitioned into MPI_MAX/MPI_MIN, which drop NaN and mix up signed zeros | [246383-maximumf-minimumf-reductions.md](246383-maximumf-minimumf-reductions.md) | [#246383](https://github.com/llvm/llvm-project/issues/246383) | none | open |
| #246384 | shard-partition asserts on a halo whose split dimension is not tensor dimension 0 | [246384-partition-halo-split-dim-index.md](246384-partition-halo-split-dim-index.md) | [#246384](https://github.com/llvm/llvm-project/issues/246384) | [#246401](https://github.com/llvm/llvm-project/pull/246401), merged 2026-12-10 | closed 2026-12-10 |

## Pull requests

All four pull requests have been merged, and the issues they fix are closed.

| PR | Title | Fixes | State |
|---|---|---|---|
| [#246398](https://github.com/llvm/llvm-project/pull/246398) | [mlir][shard] Register the dialects shard-partition creates ops of | [#246375](https://github.com/llvm/llvm-project/issues/246375) | merged 2026-12-10 (merged by fschlimb) |
| [#246399](https://github.com/llvm/llvm-project/pull/246399) | [mlir][MPI] Use Open MPI's symbol names for predefined reduction ops | [#246376](https://github.com/llvm/llvm-project/issues/246376) | merged 2026-12-11 (merged by fschlimb) |
| [#246400](https://github.com/llvm/llvm-project/pull/246400) | [mlir][MPI] Load the communicator from mpi.comm_split with its own type | [#246378](https://github.com/llvm/llvm-project/issues/246378) | merged 2026-12-12 (merged by LiRvs-Miria) |
| [#246401](https://github.com/llvm/llvm-project/pull/246401) | [mlir][shard] Index halo sizes by split dimension in UpdateHaloPattern | [#246384](https://github.com/llvm/llvm-project/issues/246384) | merged 2026-12-10 (merged by fschlimb) |
