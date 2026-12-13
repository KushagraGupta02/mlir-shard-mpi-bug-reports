# Listed findings (C1 to C3, C5, C6, C10 to C12 and V1 to V5)

These are the other crashes and the invalid-IR findings from the thread. As proposed there, they stay in this list until someone wants them filed. Each file is a full report. They were found on llvm-project main `f95203a` (2026-11-16) built with assertions, and some were checked against the source of a later main as each report says. None of them has been re-checked on current main. C1 and C5 now have fixes in review by other people, and C5 was also reported by someone else.

The state column was last checked on 2026-12-13. [STATUS.md](../STATUS.md) has the full list.

| ID | Title | Report | Upstream issue | State |
|---|---|---|---|---|
| C1 | convert-shard-to-mpi asserts on an all_gather whose input has size 1 along the gather axis | [C1-shard-to-mpi-all-gather-unit-dim.md](C1-shard-to-mpi-all-gather-unit-dim.md) | not filed | not filed; fix in review ([PR #251514](https://github.com/llvm/llvm-project/pull/251514)) |
| C2 | shard-partition asserts when a value with halos is resharded to the same split without halos | [C2-partition-drop-halo-assert.md](C2-partition-drop-halo-assert.md) | not filed | not filed |
| C3 | convert-shard-to-mpi reaches llvm_unreachable on an all_reduce with reduction = generic, which shard-partition emits for maxnumf and minnumf | [C3-shard-to-mpi-generic-reduction-unreachable.md](C3-shard-to-mpi-generic-reduction-unreachable.md) | not filed | not filed |
| C5 | convert-shard-to-mpi crashes on a sharding with sharded_dims_offsets and an unsplit dimension, which is the example from the shard.sharding docs | [C5-shard-to-mpi-offsets-unsplit-dim.md](C5-shard-to-mpi-offsets-unsplit-dim.md) | [#247579](https://github.com/llvm/llvm-project/issues/247579) (filed by someone else) | open (reported by someone else); fix in review ([PR #247957](https://github.com/llvm/llvm-project/pull/247957)) |
| C6 | shard-partition fails without any diagnostic on a non-splat tensor constant, even a replicated one | [C6-partition-non-splat-constant.md](C6-partition-non-splat-constant.md) | not filed | not filed |
| C10 | shard-partition on a function with several blocks either aborts ("operation destroyed but still has uses") or emits a broken CFG | [C10-partition-multi-block-function.md](C10-partition-multi-block-function.md) | not filed | not filed |
| C11 | sharding-propagation asserts when the users of a value are annotated differently | [C11-propagation-users-differ.md](C11-propagation-users-differ.md) | not filed | not filed |
| C12 | MPIToLLVM asserts "unsupported type" on f16, bf16, i1 and index buffers | [C12-mpi-to-llvm-unsupported-element-types.md](C12-mpi-to-llvm-unsupported-element-types.md) | not filed | not filed |
| V1 | convert-shard-to-mpi lowers update_halo on a dynamically shaped tensor by querying dimension kDynamic, and dynamic halo sizes give invalid IR | [V1-shard-to-mpi-update-halo-dynamic.md](V1-shard-to-mpi-update-halo-dynamic.md) | not filed | not filed |
| V2 | convert-shard-to-mpi emits an invalid mpi.reduce_scatter_block when reduce_scatter changes the element type | [V2-shard-to-mpi-reduce-scatter-element-type.md](V2-shard-to-mpi-reduce-scatter-element-type.md) | not filed | not filed |
| V3 | shard-partition drops the size operand of a tensor.splat with a dynamic size | [V3-partition-splat-dynamic-size.md](V3-partition-splat-dynamic-size.md) | not filed | not filed |
| V4 | After shard-partition, a call to a partitioned function keeps the callee's old argument types, so the module fails to verify | [V4-partition-call-old-signature.md](V4-partition-call-old-signature.md) | not filed | not filed |
| V5 | sharding-propagation prints `split_axes = []` for 0-d tensors, which the parser rejects | [V5-propagation-empty-split-axes-roundtrip.md](V5-propagation-empty-split-axes-roundtrip.md) | not filed | not filed |
