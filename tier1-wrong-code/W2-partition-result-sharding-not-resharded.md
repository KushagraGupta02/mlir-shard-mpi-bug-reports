# W2: shard-partition gives a linalg result its annotated sharding without resharding the computed data

Filed upstream as [#248461](https://github.com/llvm/llvm-project/issues/248461), "[fuzzer-found][MLIR][shard] shard-partition gives a linalg result its annotated sharding without resharding the data", on 2026-12-03. The issue is open as of 2026-12-13.

The issue has the full report, with the expected and actual output, the MPI results and the cause. The reproducer below is copied from it.

## Reproducer

`x` and the `outs` init are split by rows over grid axis 1, and the result of the `linalg.generic` is annotated split by rows over grid axis 0. Both give a local shape of 2x4 on the 2x2 grid.

```mlir
shard.grid @g(shape = 2x2)
func.func @f(%arg0: tensor<4x4xi32>) -> tensor<4x4xi32> {
  %ax1 = shard.sharding @g split_axes = [[1]] : !shard.sharding
  %ax0 = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %x = shard.shard %arg0 to %ax1 annotate_for_users : tensor<4x4xi32>
  %e = tensor.empty() : tensor<4x4xi32>
  %e1 = shard.shard %e to %ax1 : tensor<4x4xi32>
  %init = shard.shard %e1 to %ax1 annotate_for_users : tensor<4x4xi32>
  %y = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<4x4xi32>) outs(%init : tensor<4x4xi32>) {
  ^bb0(%a: i32, %o: i32):
    %c1 = arith.constant 1 : i32
    %s = arith.addi %a, %c1 : i32
    linalg.yield %s : i32
  } -> tensor<4x4xi32>
  %r = shard.shard %y to %ax0 : tensor<4x4xi32>
  %r1 = shard.shard %r to %ax0 annotate_for_users : tensor<4x4xi32>
  return %r1 : tensor<4x4xi32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(shard-partition,canonicalize))" repro.mlir
```

I ran this reproducer on main 8d98de81c.
