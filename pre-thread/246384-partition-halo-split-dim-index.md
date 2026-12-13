# #246384: shard-partition asserts on a halo whose split dimension is not tensor dimension 0

Filed upstream as [#246384](https://github.com/llvm/llvm-project/issues/246384), "[fuzzer-found][MLIR][shard] shard-partition asserts on a halo whose split dimension is not tensor dimension 0", on 2026-11-26, before the Discourse thread. The issue was closed on 2026-12-10.

Fixed by [#246401](https://github.com/llvm/llvm-project/pull/246401), "[mlir][shard] Index halo sizes by split dimension in UpdateHaloPattern", merged 2026-12-10.

The issue has the full report. The reproducer below is copied from it.

## Reproducer

```mlir
shard.grid @g(shape = 4)
func.func @halo(%a: tensor<8x16xi32>) -> tensor<8x16xi32> {
  %s = shard.sharding @g split_axes = [[], [0]] : !shard.sharding
  %h = shard.sharding @g split_axes = [[], [0]] halo_sizes = [1, 2] : !shard.sharding
  %a1 = shard.shard %a to %s : tensor<8x16xi32>
  %a2 = shard.shard %a1 to %h annotate_for_users : tensor<8x16xi32>
  return %a2 : tensor<8x16xi32>
}
```
`mlir-opt --pass-pipeline="builtin.module(func.func(shard-partition))" repro.mlir`
