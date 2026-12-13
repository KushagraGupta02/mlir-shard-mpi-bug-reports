# W9: shard-simplify folds minui or maxui of two min or max all_reduces into a single all_reduce

Filed upstream as [#251038](https://github.com/llvm/llvm-project/issues/251038), "[fuzzer-found][MLIR][shard] shard-simplify folds arith.minui of two all_reduce<min> into one all_reduce", on 2026-12-10. The issue is open as of 2026-12-13.

Fix in review: [PR #251309](https://github.com/llvm/llvm-project/pull/251309) by dingcyrus, open.

The issue has the full report, with the expected and actual output, the MPI results and the cause. The reproducer below is copied from it.

## Reproducer

On a grid of 2 devices, two tensors are reduced with `min` over the grid and the two results are combined with `arith.minui`:

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<1xi32>, %b: tensor<1xi32>) -> tensor<1xi32> {
  %ra = shard.all_reduce %a on @g grid_axes = [0] reduction = min : tensor<1xi32> -> tensor<1xi32>
  %rb = shard.all_reduce %b on @g grid_axes = [0] reduction = min : tensor<1xi32> -> tensor<1xi32>
  %r = arith.minui %ra, %rb : tensor<1xi32>
  return %r : tensor<1xi32>
}
```

```
mlir-opt --shard-simplify repro.mlir
```

I ran this reproducer on main 8d98de81c.
