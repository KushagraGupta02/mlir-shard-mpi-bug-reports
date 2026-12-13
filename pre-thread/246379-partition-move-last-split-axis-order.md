# #246379: shard-partition: moving the last split axis to another dimension produces the wrong device order

Filed upstream as [#246379](https://github.com/llvm/llvm-project/issues/246379), "[fuzzer-found][MLIR][shard] shard-partition: moving the last split axis to another dimension produces the wrong device order", on 2026-11-26, before the Discourse thread. The issue is open as of 2026-12-13.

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
`mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition,canonicalize))" repro.mlir`
