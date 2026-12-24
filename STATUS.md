# Status

Last checked 2026-12-23 on llvm-project main `3a5379856dc`. The issues and pull requests below were read on GitHub that day. No finding has been re-run on that commit. The filed findings were re-run on main `8d98de81c` (2026-12-03) before filing, as each issue says. The others were found on main `f95203a` (2026-11-16), and their reports say which later commits the code was compared with.

"Reports by others" lists issues about the same bug filed by someone else, and "Fix" lists open or merged pull requests that fix the bug, whoever wrote them.

## Findings from the thread

| ID | Title | Issue | Reports by others | Fix | State |
|---|---|---|---|---|---|
| [W1](tier1-wrong-code/W1-partition-linalg-index-local.md) | shard-partition keeps linalg.index in a split loop, so each device sees its local index instead of the global one | [#248437](https://github.com/llvm/llvm-project/issues/248437), filed 2026-12-03 | none | none | open |
| [W2](tier1-wrong-code/W2-partition-result-sharding-not-resharded.md) | shard-partition gives a linalg result its annotated sharding without resharding the computed data | [#248461](https://github.com/llvm/llvm-project/issues/248461), filed 2026-12-03 | none | none | open |
| [W3](tier1-wrong-code/W3-partition-tensor-empty-dynamic-split.md) | shard-partition gives tensor.empty the global size of a dynamic split dimension, so each device returns a tensor of the global shape | [#248492](https://github.com/llvm/llvm-project/issues/248492), filed 2026-12-03 | none | none | open |
| [W4](tier1-wrong-code/W4-offsets-multi-axis-shard-count-sum.md) | With sharded_dims_offsets on a dimension split over several grid axes, the shard count is the sum of the axis sizes instead of their product, so the local types are wrong | [#249203](https://github.com/llvm/llvm-project/issues/249203), filed 2026-12-05 | none | none | open |
| [W5](tier1-wrong-code/W5-shard-to-mpi-shard-shape-first-axis.md) | convert-shard-to-mpi lowers shard_shape on a dimension split over several grid axes using only the first axis | [#249242](https://github.com/llvm/llvm-project/issues/249242), filed 2026-12-05 | none | [PR #255524](https://github.com/llvm/llvm-project/pull/255524), open | open |
| [W6](tier1-wrong-code/W6-halo-pairs-after-dynamic-split.md) | In the local type of a sharding with halos, a dynamic split dimension shifts the halo pairs of the dimensions after it | [#250544](https://github.com/llvm/llvm-project/issues/250544), filed 2026-12-09 | none | none | open |
| [W7](tier1-wrong-code/W7-update-halo-wider-than-shard.md) | update_halo is lowered to an exchange with direct neighbours only, so a halo wider than a shard gets uninitialised data | [#250636](https://github.com/llvm/llvm-project/issues/250636), filed 2026-12-09 | none | none | open |
| [W8](tier1-wrong-code/W8-simplify-all-gather-of-all-slice.md) | shard-simplify folds all_gather(all_slice(x)) to x, although the input of all_slice does not have to be replicated | [#250945](https://github.com/llvm/llvm-project/issues/250945), filed 2026-12-10 | none | [PR #251309](https://github.com/llvm/llvm-project/pull/251309) by dingcyrus, open | open |
| [W9](tier1-wrong-code/W9-simplify-minui-maxui-all-reduce.md) | shard-simplify folds minui or maxui of two min or max all_reduces into a single all_reduce | [#251038](https://github.com/llvm/llvm-project/issues/251038), filed 2026-12-10 | none | [PR #251309](https://github.com/llvm/llvm-project/pull/251309) by dingcyrus, open | open |
| [C1](listed-only/C1-shard-to-mpi-all-gather-unit-dim.md) | convert-shard-to-mpi asserts on an all_gather whose input has size 1 along the gather axis | not filed | none | [PR #251514](https://github.com/llvm/llvm-project/pull/251514) by nujaa, merged 2026-12-17 | fixed by someone else, not filed |
| [C2](listed-only/C2-partition-drop-halo-assert.md) | shard-partition asserts when a value with halos is resharded to the same split without halos | not filed | none | none | not filed |
| [C3](listed-only/C3-shard-to-mpi-generic-reduction-unreachable.md) | convert-shard-to-mpi reaches llvm_unreachable on an all_reduce with reduction = generic, which shard-partition emits for maxnumf and minnumf | not filed | none | none | not filed |
| [C4](tier2-crashes/C4-partition-two-outputs-split-reduction.md) | shard-partition asserts on a linalg op with two outputs whose reduction dimension is split | [#251416](https://github.com/llvm/llvm-project/issues/251416), filed 2026-12-11 | none | none | open |
| [C5](listed-only/C5-shard-to-mpi-offsets-unsplit-dim.md) | convert-shard-to-mpi crashes on a sharding with sharded_dims_offsets and an unsplit dimension, which is the example from the shard.sharding docs | not filed | [#247579](https://github.com/llvm/llvm-project/issues/247579) by lin334141-cell, open | [PR #247957](https://github.com/llvm/llvm-project/pull/247957) by Xinlong-Chen, open | open (report by someone else) |
| [C6](listed-only/C6-partition-non-splat-constant.md) | shard-partition fails without any diagnostic on a non-splat tensor constant, even a replicated one | not filed | none | none | not filed |
| [C7](tier2-crashes/C7-tosa-mul-shift-sharding.md) | sharding-propagation and shard-partition abort on every split tosa.mul, because the shift operand gets the sharding of the data operands | [#251510](https://github.com/llvm/llvm-project/issues/251510), filed 2026-12-11 | none | none | open |
| [C8](tier2-crashes/C8-tosa-matmul-no-partition.md) | shard-partition asserts on every sharded tosa.matmul, as MatMulOpSharding has no partition method | [#251838](https://github.com/llvm/llvm-project/issues/251838), filed 2026-12-12 | none | [PR #252007](https://github.com/llvm/llvm-project/pull/252007), open | open |
| [C9](tier2-crashes/C9-tosa-broadcast-operand-split.md) | sharding-propagation gives a broadcast (size 1) operand of a TOSA elementwise op the split of the result, and shard-partition then asserts | [#256050](https://github.com/llvm/llvm-project/issues/256050), filed 2026-12-24 | none | none | open |
| [C10](listed-only/C10-partition-multi-block-function.md) | shard-partition on a function with several blocks either aborts ("operation destroyed but still has uses") or emits a broken CFG | not filed | none | none | not filed |
| [C11](listed-only/C11-propagation-users-differ.md) | sharding-propagation asserts when the users of a value are annotated differently | not filed | none | none | not filed |
| [C12](listed-only/C12-mpi-to-llvm-unsupported-element-types.md) | MPIToLLVM asserts "unsupported type" on f16, bf16, i1 and index buffers | not filed | none | none | not filed |
| [V1](listed-only/V1-shard-to-mpi-update-halo-dynamic.md) | convert-shard-to-mpi lowers update_halo on a dynamically shaped tensor by querying dimension kDynamic, and dynamic halo sizes give invalid IR | not filed | none | none | not filed |
| [V2](listed-only/V2-shard-to-mpi-reduce-scatter-element-type.md) | convert-shard-to-mpi emits an invalid mpi.reduce_scatter_block when reduce_scatter changes the element type | not filed | none | none | not filed |
| [V3](listed-only/V3-partition-splat-dynamic-size.md) | shard-partition drops the size operand of a tensor.splat with a dynamic size | not filed | none | none | not filed |
| [V4](listed-only/V4-partition-call-old-signature.md) | After shard-partition, a call to a partitioned function keeps the callee's old argument types, so the module fails to verify | not filed | none | none | not filed |
| [V5](listed-only/V5-propagation-empty-split-axes-roundtrip.md) | sharding-propagation prints `split_axes = []` for 0-d tensors, which the parser rejects | not filed | none | none | not filed |

## Filed before the thread

| ID | Title | Issue | Fix | State |
|---|---|---|---|---|
| [#246375](pre-thread/246375-partition-missing-dependent-dialects.md) | shard-partition aborts on inputs without tensor ops: missing dependentDialects | [#246375](https://github.com/llvm/llvm-project/issues/246375) | [#246398](https://github.com/llvm/llvm-project/pull/246398), merged 2026-12-10 | closed 2026-12-10 |
| [#246376](pre-thread/246376-mpi-to-llvm-openmpi-op-symbols.md) | MPIToLLVM (Open MPI): reduction ops lowered to nonexistent symbols ompi_mpi_max etc. | [#246376](https://github.com/llvm/llvm-project/issues/246376) | [#246399](https://github.com/llvm/llvm-project/pull/246399), merged 2026-12-11 | closed 2026-12-11 |
| [#246378](pre-thread/246378-mpi-to-llvm-comm-split-handle.md) | MPIToLLVM: mpi.comm_split loads the new communicator as i32, truncating Open MPI's pointer handle | [#246378](https://github.com/llvm/llvm-project/issues/246378) | [#246400](https://github.com/llvm/llvm-project/pull/246400), merged 2026-12-12 | closed 2026-12-12 |
| [#246379](pre-thread/246379-partition-move-last-split-axis-order.md) | shard-partition: moving the last split axis to another dimension produces the wrong device order | [#246379](https://github.com/llvm/llvm-project/issues/246379) | none | open |
| [#246380](pre-thread/246380-partition-column-to-row-blocks.md) | shard-partition: resharding column blocks to row blocks gathers blocks of different rows | [#246380](https://github.com/llvm/llvm-project/issues/246380) | none | open |
| [#246381](pre-thread/246381-unsigned-max-min-reductions.md) | unsigned max/min reductions are partitioned into signed MPI_MAX/MPI_MIN | [#246381](https://github.com/llvm/llvm-project/issues/246381) | none | open |
| [#246382](pre-thread/246382-shard-to-mpi-grid-axes-order.md) | convert-shard-to-mpi ignores the order of grid_axes when they cover the whole grid | [#246382](https://github.com/llvm/llvm-project/issues/246382) | none | open |
| [#246383](pre-thread/246383-maximumf-minimumf-reductions.md) | arith.maximumf/minimumf reductions are partitioned into MPI_MAX/MPI_MIN, which drop NaN and mix up signed zeros | [#246383](https://github.com/llvm/llvm-project/issues/246383) | none | open |
| [#246384](pre-thread/246384-partition-halo-split-dim-index.md) | shard-partition asserts on a halo whose split dimension is not tensor dimension 0 | [#246384](https://github.com/llvm/llvm-project/issues/246384) | [#246401](https://github.com/llvm/llvm-project/pull/246401), merged 2026-12-10 | closed 2026-12-10 |

## How the list is kept

The state of each issue and pull request is read from GitHub. Reports and fixes by other people were found with two searches of llvm/llvm-project. The first looks for issues and pull requests opened since 2026-11-16 that have "shard" or "MPI" in the title or carry the `mlir:shard` label. The second looks for pull requests that mention one of the issues above.
