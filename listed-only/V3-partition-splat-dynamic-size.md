# V3: shard-partition drops the size operand of a tensor.splat with a dynamic size

Not filed upstream.

- Component: `mlir/lib/Dialect/Tensor/Extensions/ShardingInterfaceImpl.cpp`, `CreatorOpShardingInterface<OpTy>::partition` (lines 63 to 91 on main `0826adf`), which is registered for both `tensor.empty` and `tensor.splat` (line 109). In the branch for a non-static local type, the dynamic sizes are read as `partitionedOperands[++currOldOprndNum]` starting at `currOldOprndNum = -1` (lines 68 and 87), and the op is rebuilt as `OpTy::create(builder, loc, shardType, newOperands)` (line 90).
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions. The file was byte-identical on main `0826adf` (2026-11-26). This has not been re-checked on current main.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @f(%v: f32, %n: index) -> tensor<?x4xf32> {
  %s = shard.sharding @g split_axes = [[], [0]] : !shard.sharding
  %t = tensor.splat %v[%n] : tensor<?x4xf32>
  %t1 = shard.shard %t to %s : tensor<?x4xf32>
  %t2 = shard.shard %t1 to %s annotate_for_users : tensor<?x4xf32>
  return %t2 : tensor<?x4xf32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(shard-partition))" sp1.mlir
```

## Actual behaviour

```
sp1.mlir:4:8: error: 'tensor.splat' op incorrect number of dynamic sizes, has 0, expected 1
note: see current operation: %0 = "tensor.splat"(%arg0) : (f32) -> tensor<?x2xf32>
```

The pass output fails the verifier. The element `%v` is taken as the first size, and the real size `%n` is dropped. The same happens when the dynamic dimension itself is split (`split_axes = [[0]]`).

## Expected behaviour

`tensor.splat %v[%n] : tensor<?x2xf32>`. As a control, a static `tensor.splat %v : tensor<8x4xf32>` with the same sharding partitions to `tensor<8x2xf32>`.

## Cause

The shared creator-op model assumes that every operand is a dynamic size. That is right for `tensor.empty`, whose operands are all sizes. For `tensor.splat` the operand list is the element followed by the sizes, so the index into `partitionedOperands` is off by one and the rebuilt op has no size operands.

## Notes

- This is distinct from W3 ([#248492](https://github.com/llvm/llvm-project/issues/248492)), where a split dynamic dimension of `tensor.empty` keeps the global size. W3 is in the same function, in the `else if (oldType.isDynamicDim(i))` branch. Fixing that branch to use `shard_shape` would still leave the operand layout of `tensor.splat` wrong.
