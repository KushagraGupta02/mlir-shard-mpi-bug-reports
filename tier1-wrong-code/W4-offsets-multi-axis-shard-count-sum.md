# W4: With sharded_dims_offsets on a dimension split over several grid axes, the shard count is the sum of the axis sizes instead of their product, so the local types are wrong

Filed upstream as [#249203](https://github.com/llvm/llvm-project/issues/249203), "[fuzzer-found][MLIR][shard] sharded_dims_offsets on a dimension split over several grid axes counts the shards as a sum", on 2026-12-05. The issue is open as of 2026-12-13.

Related: [PR #248800](https://github.com/llvm/llvm-project/pull/248800) by LiRvs-Miria, merged 2026-12-11, moved the verifier's loop that the issue mentions into a helper. The merged helper still adds up the axis sizes, so it does not fix W4.

The issue has the full report, with the expected and actual output, the MPI results and the cause. The reproducer below is copied from it.

## Reproducer

The tensor dimension is split over both axes of a 2x3 grid, so it has 6 shards and 7 offsets. The last shard holds elements 5 to 11.

```mlir
shard.grid @g(shape = 2x3)
func.func @f(%a: tensor<12xi32>) -> tensor<12xi32> {
  %s = shard.sharding @g split_axes = [[0, 1]] sharded_dims_offsets = [0, 1, 2, 3, 4, 5, 12] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<12xi32>
  %e = tensor.empty() : tensor<12xi32>
  %e1 = shard.shard %e to %s : tensor<12xi32>
  %e2 = shard.shard %e1 to %s annotate_for_users : tensor<12xi32>
  %0 = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]} ins(%a1 : tensor<12xi32>) outs(%e2 : tensor<12xi32>) {
  ^bb0(%x: i32, %o: i32):
    %y = arith.addi %x, %x : i32
    linalg.yield %y : i32
  } -> tensor<12xi32>
  %1 = shard.shard %0 to %s : tensor<12xi32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<12xi32>
  return %2 : tensor<12xi32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(shard-partition,canonicalize))" repro.mlir
```

I ran this reproducer on main 8d98de81c.
