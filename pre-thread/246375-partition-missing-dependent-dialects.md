# #246375: shard-partition aborts on inputs without tensor ops: missing dependentDialects

Filed upstream as [#246375](https://github.com/llvm/llvm-project/issues/246375), "[fuzzer-found][MLIR][shard] shard-partition aborts on inputs without tensor ops: missing dependentDialects", on 2026-11-26, before the Discourse thread. The issue was closed on 2026-12-10.

Fixed by [#246398](https://github.com/llvm/llvm-project/pull/246398), "[mlir][shard] Register the dialects shard-partition creates ops of", merged 2026-12-10.

The issue has the full report. The reproducer below is copied from it.

## Reproducer

```mlir
shard.grid @grid_3d(shape = 2x2x2)
func.func @move_last_split_axis_to_front_of_target_dim(
  %arg0: tensor<8x16xf32>
) -> tensor<8x16xf32> {
  %s0 = shard.sharding @grid_3d split_axes = [[0, 1], [2]] : !shard.sharding
  %0 = shard.shard %arg0 to %s0 : tensor<8x16xf32>
  %s1 = shard.sharding @grid_3d split_axes = [[0], [1, 2]] : !shard.sharding
  %1 = shard.shard %0 to %s1 annotate_for_users : tensor<8x16xf32>
  return %1 : tensor<8x16xf32>
}
```
`mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition))" repro.mlir`
