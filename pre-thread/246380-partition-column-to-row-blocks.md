# #246380: shard-partition: resharding column blocks to row blocks gathers blocks of different rows

Filed upstream as [#246380](https://github.com/llvm/llvm-project/issues/246380), "[fuzzer-found][MLIR][shard] shard-partition: resharding column blocks to row blocks gathers blocks of different rows", on 2026-11-26, before the Discourse thread. The issue is open as of 2026-12-13.

The issue has the full report. The reproducer below is copied from it.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @swap(%a: tensor<16x8xf32>) -> tensor<16x8xf32> {
  %s0 = shard.sharding @g split_axes = [[], [0]] : !shard.sharding
  %s1 = shard.sharding @g split_axes = [[0], []] : !shard.sharding
  %0 = shard.shard %a to %s0 : tensor<16x8xf32>
  %1 = shard.shard %0 to %s1 annotate_for_users : tensor<16x8xf32>
  return %1 : tensor<16x8xf32>
}
```
`mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition,canonicalize))" repro.mlir`
