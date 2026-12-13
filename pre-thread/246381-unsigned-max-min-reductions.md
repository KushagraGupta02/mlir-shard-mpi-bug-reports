# #246381: unsigned max/min reductions are partitioned into signed MPI_MAX/MPI_MIN

Filed upstream as [#246381](https://github.com/llvm/llvm-project/issues/246381), "[fuzzer-found][MLIR][shard] unsigned max/min reductions are partitioned into signed MPI_MAX/MPI_MIN", on 2026-11-26, before the Discourse thread. The issue is open as of 2026-12-13.

The issue has the full report. The reproducer below is copied from it.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<8x16xi32>) -> tensor<8xi32> {
  %sa = shard.sharding @g split_axes = [[], [0]] : !shard.sharding
  %sr = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %sa : tensor<8x16xi32>
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8xi32>
  %f = linalg.fill ins(%z : i32) outs(%e : tensor<8xi32>) -> tensor<8xi32>
  %0 = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i)>], iterator_types = ["parallel", "reduction"]} ins(%a1 : tensor<8x16xi32>) outs(%f : tensor<8xi32>) {
  ^bb0(%x: i32, %o: i32):
    %y = arith.maxui %x, %o : i32
    linalg.yield %y : i32
  } -> tensor<8xi32>
  %1 = shard.shard %0 to %sr : tensor<8xi32>
  %2 = shard.shard %1 to %sr annotate_for_users : tensor<8xi32>
  return %2 : tensor<8xi32>
}
```
`mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition,canonicalize))" repro.mlir | mlir-opt --convert-shard-to-mpi`
