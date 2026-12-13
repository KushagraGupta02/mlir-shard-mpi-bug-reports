# W8: shard-simplify folds all_gather(all_slice(x)) to x, although the input of all_slice does not have to be replicated

Filed upstream as [#250945](https://github.com/llvm/llvm-project/issues/250945), "[fuzzer-found][MLIR][shard] shard-simplify folds all_gather(all_slice(x)) to x although x need not be the same on every device", on 2026-12-10. The issue is open as of 2026-12-13.

Fix in review: [PR #251309](https://github.com/llvm/llvm-project/pull/251309) by dingcyrus, open.

The issue has the full report, with the expected and actual output, the MPI results and the cause. The reproducer below is copied from it.

## Reproducer

On a grid of 2 devices, each device slices its local tensor and the slices are gathered again:

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<4xi32>) -> tensor<4xi32> {
  %s = shard.all_slice %a on @g grid_axes = [0] slice_axis = 0 : tensor<4xi32> -> tensor<2xi32>
  %r = shard.all_gather %s on @g grid_axes = [0] gather_axis = 0 : tensor<2xi32> -> tensor<4xi32>
  return %r : tensor<4xi32>
}
```

```
mlir-opt --shard-simplify repro.mlir
```

I ran this reproducer on main 8d98de81c.
