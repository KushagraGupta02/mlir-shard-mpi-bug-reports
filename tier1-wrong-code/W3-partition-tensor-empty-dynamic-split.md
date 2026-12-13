# W3: shard-partition gives tensor.empty the global size of a dynamic split dimension, so each device returns a tensor of the global shape

Filed upstream as [#248492](https://github.com/llvm/llvm-project/issues/248492), "[fuzzer-found][MLIR][shard] shard-partition gives tensor.empty the global size of a dynamic split dimension", on 2026-12-03. The issue is open as of 2026-12-13.

The issue has the full report, with the expected and actual output, the MPI results and the cause. The reproducer below is copied from it.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<?x4xf32>, %n: index) -> tensor<?x4xf32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<?x4xf32>
  %e = tensor.empty(%n) : tensor<?x4xf32>
  %e1 = shard.shard %e to %s : tensor<?x4xf32>
  %e2 = shard.shard %e1 to %s annotate_for_users : tensor<?x4xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>], iterator_types = ["parallel", "parallel"]} ins(%a1 : tensor<?x4xf32>) outs(%e2 : tensor<?x4xf32>) {
  ^bb0(%x: f32, %o: f32):
    %y = arith.addf %x, %x : f32
    linalg.yield %y : f32
  } -> tensor<?x4xf32>
  %1 = shard.shard %0 to %s : tensor<?x4xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<?x4xf32>
  return %2 : tensor<?x4xf32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(shard-partition,canonicalize))" repro.mlir
```

`%n` is the global number of rows, as in the unpartitioned program. I ran this reproducer on main 8d98de81c.
