# Wrong results at run time (W1 to W9)

Each of these gives a wrong result when the partitioned program is lowered to LLVM and run under `mpirun`, compared with the same program run without sharding. In the thread these were proposed to be filed first. All nine are now filed with the `[fuzzer-found]` template, and each issue links back to the thread. The issues have the full reports, including the MPI runs and a control case.

The state column was last checked on 2026-12-13. [STATUS.md](../STATUS.md) has the full list.

| ID | Title | Report | Upstream issue | State |
|---|---|---|---|---|
| W1 | shard-partition keeps linalg.index in a split loop, so each device sees its local index instead of the global one | [W1-partition-linalg-index-local.md](W1-partition-linalg-index-local.md) | [#248437](https://github.com/llvm/llvm-project/issues/248437) | open |
| W2 | shard-partition gives a linalg result its annotated sharding without resharding the computed data | [W2-partition-result-sharding-not-resharded.md](W2-partition-result-sharding-not-resharded.md) | [#248461](https://github.com/llvm/llvm-project/issues/248461) | open |
| W3 | shard-partition gives tensor.empty the global size of a dynamic split dimension, so each device returns a tensor of the global shape | [W3-partition-tensor-empty-dynamic-split.md](W3-partition-tensor-empty-dynamic-split.md) | [#248492](https://github.com/llvm/llvm-project/issues/248492) | open |
| W4 | With sharded_dims_offsets on a dimension split over several grid axes, the shard count is the sum of the axis sizes instead of their product, so the local types are wrong | [W4-offsets-multi-axis-shard-count-sum.md](W4-offsets-multi-axis-shard-count-sum.md) | [#249203](https://github.com/llvm/llvm-project/issues/249203) | open |
| W5 | convert-shard-to-mpi lowers shard_shape on a dimension split over several grid axes using only the first axis | [W5-shard-to-mpi-shard-shape-first-axis.md](W5-shard-to-mpi-shard-shape-first-axis.md) | [#249242](https://github.com/llvm/llvm-project/issues/249242) | open |
| W6 | In the local type of a sharding with halos, a dynamic split dimension shifts the halo pairs of the dimensions after it | [W6-halo-pairs-after-dynamic-split.md](W6-halo-pairs-after-dynamic-split.md) | [#250544](https://github.com/llvm/llvm-project/issues/250544) | open |
| W7 | update_halo is lowered to an exchange with direct neighbours only, so a halo wider than a shard gets uninitialised data | [W7-update-halo-wider-than-shard.md](W7-update-halo-wider-than-shard.md) | [#250636](https://github.com/llvm/llvm-project/issues/250636) | open |
| W8 | shard-simplify folds all_gather(all_slice(x)) to x, although the input of all_slice does not have to be replicated | [W8-simplify-all-gather-of-all-slice.md](W8-simplify-all-gather-of-all-slice.md) | [#250945](https://github.com/llvm/llvm-project/issues/250945) | open; fix in review ([PR #251309](https://github.com/llvm/llvm-project/pull/251309)) |
| W9 | shard-simplify folds minui or maxui of two min or max all_reduces into a single all_reduce | [W9-simplify-minui-maxui-all-reduce.md](W9-simplify-minui-maxui-all-reduce.md) | [#251038](https://github.com/llvm/llvm-project/issues/251038) | open; fix in review ([PR #251309](https://github.com/llvm/llvm-project/pull/251309)) |
