# #246383: arith.maximumf/minimumf reductions are partitioned into MPI_MAX/MPI_MIN, which drop NaN and mix up signed zeros

Filed upstream as [#246383](https://github.com/llvm/llvm-project/issues/246383), "[fuzzer-found][MLIR][shard] arith.maximumf/minimumf reductions are partitioned into MPI_MAX/MPI_MIN, which drop NaN and mix up signed zeros", on 2026-11-26, before the Discourse thread. The issue is open as of 2026-12-13.

The issue has the full report. The reproducer below is copied from it.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<4x8xf32>) -> tensor<4xf32> {
  %sa = shard.sharding @g split_axes = [[], [0]] : !shard.sharding
  %sr = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %sa : tensor<4x8xf32>
  %z = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<4xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<4xf32>) -> tensor<4xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i)>], iterator_types = ["parallel", "reduction"]} ins(%a1 : tensor<4x8xf32>) outs(%f : tensor<4xf32>) {
  ^bb0(%x: f32, %o: f32):
    %y = arith.maximumf %x, %o : f32
    linalg.yield %y : f32
  } -> tensor<4xf32>
  %1 = shard.shard %0 to %sr : tensor<4xf32>
  %2 = shard.shard %1 to %sr annotate_for_users : tensor<4xf32>
  return %2 : tensor<4xf32>
}
```
`mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition,canonicalize))" repro.mlir | mlir-opt --convert-shard-to-mpi`
