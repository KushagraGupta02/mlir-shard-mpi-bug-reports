# C9: sharding-propagation gives a broadcast (size 1) operand of a TOSA elementwise op the split of the result, and shard-partition then asserts

Filed upstream as [#256050](https://github.com/llvm/llvm-project/issues/256050), "[fuzzer-found][MLIR][shard] sharding-propagation splits the size-1 broadcast operand of a TOSA elementwise op and shard-partition asserts", on 2026-12-24, after the sign-off in [post 7](https://discourse.llvm.org/t/reporting-about-25-bugs-in-mlirs-shard-partitioning-and-mpi-lowering/93025/7) of the thread. Before filing it was re-checked on main `e34892a5449e` (2026-12-23), where it still asserts, and the files involved are unchanged on main `df06aa1aba96` (2026-12-24).

- Component: `ElementwiseShardingInterface::getIndexingMaps` in `mlir/include/mlir/Dialect/Shard/Interfaces/ShardingInterfaceImpl.h`, which gives every operand and result the identity map of the first operand's rank. It is registered for `tosa.add`, `tosa.sub`, `tosa.maximum`, `tosa.select`, `tosa.equal` and other elementwise ops in `mlir/lib/Dialect/Tosa/Extensions/ShardingInterfaceImpl.cpp` (lines 118 to 124 on main `0826adf`). The assertion is in `shardDimension` (`ShardOps.h`, `dimSize % shardCount == 0`).
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions. The files involved were byte-identical on main `0826adf` (2026-11-26). This has not been re-checked on current main.
- Related: C7 ([#251510](https://github.com/llvm/llvm-project/issues/251510)) goes through the same interface with a different trigger, the shift operand of `tosa.mul`.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<8x4xf32>, %b: tensor<1x4xf32>) -> tensor<8x4xf32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<8x4xf32>
  %0 = tosa.add %a1, %b : (tensor<8x4xf32>, tensor<1x4xf32>) -> tensor<8x4xf32>
  %1 = shard.shard %0 to %s : tensor<8x4xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<8x4xf32>
  return %2 : tensor<8x4xf32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition))" repro.mlir
```

## Actual behaviour

`sharding-propagation` annotates `%b : tensor<1x4xf32>` with `split_axes = [[0]]`, so one row is split over two devices. `shard-partition` then aborts with `Assertion 'dimSize % shardCount == 0' failed` in `shardDimension`.

## Expected behaviour

The size 1 operand stays replicated along the broadcast dimension. Partitioning then gives a local `tosa.add (tensor<4x4xf32>, tensor<1x4xf32>)`, which is what one gets by annotating `%b` as replicated by hand.

## Cause

TOSA broadcasts size 1 dimensions of operands of equal rank, and the identity map ties such a dimension to the loop of the result. The elementwise model does not know about this broadcasting, so propagation splits a dimension that has one element.
