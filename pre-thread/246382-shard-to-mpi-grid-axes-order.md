# #246382: convert-shard-to-mpi ignores the order of grid_axes when they cover the whole grid

Filed upstream as [#246382](https://github.com/llvm/llvm-project/issues/246382), "[fuzzer-found][MLIR][shard] convert-shard-to-mpi ignores the order of grid_axes when they cover the whole grid", on 2026-11-26, before the Discourse thread. The issue is open as of 2026-12-13.

The issue has the full report. The reproducer below is copied from it.

## Reproducer

```mlir
shard.grid @g(shape = 2x2)
func.func @f(%a: tensor<8x4xi32>) -> tensor<8x4xi32> {
  %s = shard.sharding @g split_axes = [[1, 0]] : !shard.sharding
  %r = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %s : tensor<8x4xi32>
  %a2 = shard.shard %a1 to %r annotate_for_users : tensor<8x4xi32>
  return %a2 : tensor<8x4xi32>
}
```
`mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition,canonicalize))" repro.mlir | mlir-opt --convert-shard-to-mpi`
