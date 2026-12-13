# V2: convert-shard-to-mpi emits an invalid mpi.reduce_scatter_block when reduce_scatter changes the element type

Not filed upstream.

- Component: `mlir/lib/Conversion/ShardToMPI/ShardToMPI.cpp`, `ConvertReduceScatterOp::matchAndRewrite` (lines 623 to 772). The input buffer is passed to `mpi::ReduceScatterBlockOp` in its own element type, while the output buffer has the result element type.
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions, with the missing `dependentDialects` of `shard-partition` added (#246375). `ShardToMPI.cpp` was unchanged on main `6e35685` (2026-11-26). This has not been re-checked on current main.

## Reproducer

This is the example from the `shard.reduce_scatter` documentation (`ShardOps.td`), which reduces `f32` pieces into an `f64` result.

```mlir
shard.grid @grid0(shape = 2x2)
func.func @f(%0: tensor<2x2xf32>) -> tensor<1x2xf64> {
  %1 = shard.reduce_scatter %0 on @grid0 grid_axes = [1] reduction = max scatter_dim = 0 : tensor<2x2xf32> -> tensor<1x2xf64>
  return %1 : tensor<1x2xf64>
}
```

```
mlir-opt --convert-shard-to-mpi repro.mlir
```

## Actual behaviour

```
error: 'mpi.reduce_scatter_block' op sendbuf and recvbuf must have the same element type
```

This also turns a program that lowers into one that does not. `shard-simplify` rewrites `all_slice(all_reduce(x))` into `reduce_scatter(x)` (`AllReduceAllSliceSimplification` in `Simplify.cpp`) and keeps the widening:

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<4xi8>) -> tensor<2xi32> {
  %s = shard.all_reduce %a on @g grid_axes = [0] reduction = sum : tensor<4xi8> -> tensor<4xi32>
  %r = shard.all_slice %s on @g grid_axes = [0] slice_axis = 0 : tensor<4xi32> -> tensor<2xi32>
  return %r : tensor<2xi32>
}
```

As written this lowers with `--convert-shard-to-mpi` and gives the right sums under `mpirun` on 2 ranks (Open MPI 4.1.6, with inputs chosen so that the `i8` sums overflow and the `i32` ones do not). After `mlir-opt --shard-simplify` it becomes `shard.reduce_scatter %arg0 ... : tensor<4xi8> -> tensor<2xi32>`, and `--convert-shard-to-mpi` fails with the error above.

## Expected behaviour

The input is converted to the result element type before `mpi.reduce_scatter_block`, as the all-reduce lowering does. Alternatively the simplification could skip all-reduces that change the element type, as the all-reduce endomorphism patterns in the same file already do.

## Cause

`ConvertAllReduceOp` handles a different result element type by first copying the input into a buffer of the result type (`linalg.copy`), and `shard.all_reduce` documents that "each input element is converted to the result element type". `ConvertReduceScatterOp` has no such step. On the `scatter_dim != 0` path it also builds `RankedTensorType::get(inputShape, elemType)` with the result's element type for the input.

## Notes

- The documentation example writes `reduction = <max>`, which the parser rejects ("expected string or keyword containing one of the following enum values for attribute 'reduction'"), while `reduction = max` parses. The `shard.all_reduce` example has the same `<max>` spelling.
