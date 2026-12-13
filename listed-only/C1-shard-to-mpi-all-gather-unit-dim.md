# C1: convert-shard-to-mpi asserts on an all_gather whose input has size 1 along the gather axis

Not filed upstream. Someone else has since sent a fix for the same assertion, [PR #251514](https://github.com/llvm/llvm-project/pull/251514) ("[mlir][Shard] Lower MPI all-gathers of unit-sized shards", open on 2026-12-13).

- Component: `mlir/lib/Conversion/ShardToMPI/ShardToMPI.cpp`, `ConvertAllGatherOp::matchAndRewrite` (lines 805 to 811).
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions, with the missing `dependentDialects` of `shard-partition` added (#246375). `ShardToMPI.cpp` was unchanged on main `6e35685` (2026-11-26). This has not been re-checked on current main.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<1x4xi32>) -> tensor<2x4xi32> {
  %r = shard.all_gather %a on @g grid_axes = [0] gather_axis = 0 : tensor<1x4xi32> -> tensor<2x4xi32>
  return %r : tensor<2x4xi32>
}
```

```
mlir-opt --convert-shard-to-mpi repro.mlir
```

The same op comes out of `shard-partition` whenever a dimension whose shards have one element is gathered again. An example is 2 rows split over 2 devices and then replicated:

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<2x4xi32>) -> tensor<2x4xi32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %r = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %s : tensor<2x4xi32>
  %a2 = shard.shard %a1 to %r annotate_for_users : tensor<2x4xi32>
  return %a2 : tensor<2x4xi32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition,canonicalize))" repro2.mlir | mlir-opt --convert-shard-to-mpi
```

The partitioner emits `shard.all_gather %arg0 on @g grid_axes = [0] gather_axis = 0 : tensor<1x4xi32> -> tensor<2x4xi32>`.

## Actual behaviour

```
mlir-opt: mlir/lib/Conversion/ShardToMPI/ShardToMPI.cpp:808: virtual LogicalResult (anonymous namespace)::ConvertAllGatherOp::matchAndRewrite(AllGatherOp, OpAdaptor, ConversionPatternRewriter &) const: Assertion `outputDimOnAxis == inputDimOnAxis' failed.
```

## Expected behaviour

The gather is lowered like any other (`MPI_Allgather` into a `2x1x4` buffer, then collapsed to `2x4`), as it is for `tensor<2x4xi32> -> tensor<4x4xi32>`, which converts fine.

## Cause

The pattern has a shortcut for a size-1 input dimension:

```cpp
if (inputDimOnAxis == 1) {
  assert(outputDimOnAxis == inputDimOnAxis);
  rewriter.replaceOp(op, adaptor.getInput());
  return success();
}
```

A size-1 input dimension does not mean that nothing is gathered, since here the result has 2 rows. Without assertions the op is replaced by its `tensor<1x4xi32>` input where a `tensor<2x4xi32>` is expected. The shortcut presumably means that the group has one device, which is `outputDimOnAxis == inputDimOnAxis`. Testing that instead of `inputDimOnAxis == 1` would keep the shortcut for its intended case.

## Notes

- Control: the same op on `tensor<2x4xi32> -> tensor<4x4xi32>` lowers to one `mpi.allgather`.
- The gather axis does not matter. `tensor<4x1xi32> -> tensor<4x2xi32>` with `gather_axis = 1` asserts the same way.
- In about 2,300 generated shard programs (resharding, matmuls and reductions on 1-D to 3-D grids) this was the most frequent crash of `--convert-shard-to-mpi` (81 programs). It hits every program in which a dimension with one element per shard is gathered again.
