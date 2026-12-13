# W5: convert-shard-to-mpi lowers shard_shape on a dimension split over several grid axes using only the first axis

Filed upstream as [#249242](https://github.com/llvm/llvm-project/issues/249242), "[fuzzer-found][MLIR][shard] convert-shard-to-mpi computes shard_shape from the first split axis only", on 2026-12-05. The issue is open as of 2026-12-13.

The issue has the full report, with the expected and actual output, the MPI results and the cause. The reproducer below is copied from it.

## Reproducer

Each device of a 2x2 grid asks for its local size of a dimension of 6 elements that is split over both grid axes, and returns it.

```mlir
shard.grid @g(shape = 2x2)
func.func @f(%x: tensor<1xi64>) -> tensor<1xi64> {
  %s = shard.sharding @g split_axes = [[0, 1]] : !shard.sharding
  %idx:2 = shard.process_multi_index on @g : index, index
  %c6 = arith.constant 6 : index
  %sz = shard.shard_shape dims = [%c6] sharding = %s device = [%idx#0, %idx#1] : index
  %i = arith.index_cast %sz : index to i64
  %t = tensor.from_elements %i : tensor<1xi64>
  return %t : tensor<1xi64>
}
```

```
mlir-opt --convert-shard-to-mpi --canonicalize repro.mlir
```

I ran this reproducer on main 8d98de81c.
