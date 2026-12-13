# W1: shard-partition keeps linalg.index in a split loop, so each device sees its local index instead of the global one

Filed upstream as [#248437](https://github.com/llvm/llvm-project/issues/248437), "[fuzzer-found][MLIR][shard] shard-partition leaves linalg.index local in a split loop", on 2026-12-03. The issue is open as of 2026-12-13.

The issue has the full report, with the expected and actual output, the MPI results and the cause. The reproducer below is copied from it.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<8xi32>) -> tensor<8xi32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<8xi32>
  %e = tensor.empty() : tensor<8xi32>
  %0 = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]} ins(%a1 : tensor<8xi32>) outs(%e : tensor<8xi32>) {
  ^bb0(%x: i32, %o: i32):
    %i = linalg.index 0 : index
    %v = arith.index_cast %i : index to i32
    %y = arith.addi %x, %v : i32
    linalg.yield %y : i32
  } -> tensor<8xi32>
  %1 = shard.shard %0 to %s : tensor<8xi32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<8xi32>
  return %2 : tensor<8xi32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition,canonicalize))" repro.mlir
```

I ran this reproducer on main 8d98de81c.
