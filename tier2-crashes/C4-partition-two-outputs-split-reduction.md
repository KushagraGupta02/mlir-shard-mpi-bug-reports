# C4: shard-partition asserts on a linalg op with two outputs whose reduction dimension is split

Filed upstream as [#251416](https://github.com/llvm/llvm-project/issues/251416), "[fuzzer-found][MLIR][shard] shard-partition asserts on a linalg op with two outputs when its reduction dimension is split", on 2026-12-11. The issue is open as of 2026-12-13.

The issue has the full report, with the expected and actual output and the cause. The reproducer below is copied from it.

## Reproducer

A `linalg.generic` with two outputs computes a sum and a maximum over the second dimension in one pass. The second dimension of the input is split over a grid of 2 devices, and both results are replicated:

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<4x8xi32>, %i0: tensor<4xi32>, %i1: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
  %s = shard.sharding @g split_axes = [[], [0]] : !shard.sharding
  %r = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<4x8xi32>
  %0:2 = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i)>, affine_map<(i, j) -> (i)>], iterator_types = ["parallel", "reduction"]} ins(%a1 : tensor<4x8xi32>) outs(%i0, %i1 : tensor<4xi32>, tensor<4xi32>) {
  ^bb0(%x: i32, %o: i32, %p: i32):
    %y = arith.addi %x, %o : i32
    %z = arith.maxsi %x, %p : i32
    linalg.yield %y, %z : i32, i32
  } -> (tensor<4xi32>, tensor<4xi32>)
  %1 = shard.shard %0#0 to %r : tensor<4xi32>
  %2 = shard.shard %1 to %r annotate_for_users : tensor<4xi32>
  %3 = shard.shard %0#1 to %r : tensor<4xi32>
  %4 = shard.shard %3 to %r annotate_for_users : tensor<4xi32>
  return %2, %4 : tensor<4xi32>, tensor<4xi32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition))" repro.mlir
```

I ran this reproducer on main 8d98de81c.
