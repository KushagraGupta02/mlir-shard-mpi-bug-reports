# C6: shard-partition fails without any diagnostic on a non-splat tensor constant, even a replicated one

Not filed upstream.

- Component: `mlir/lib/Dialect/Arith/Extensions/ShardingInterfaceImpl.cpp`, `ConstantShardingInterface::partition` (lines 76 to 78: `if (!value.isSplat() || !resultShardings[0]) { // Currently non-splat constants are not supported. return failure(); }`), and `partitionOperation` in `mlir/lib/Dialect/Shard/Transforms/Partition.cpp`, which passes the failure up without emitting anything.
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions, with the missing `dependentDialects` of `shard-partition` added (#246375). Both files were unchanged on main `6e35685` (2026-11-26). This has not been re-checked on current main.

## Reproducer

Everything is replicated, and the constant is a plain bias vector.

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<4xi32>) -> tensor<4xi32> {
  %r = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %r annotate_for_users : tensor<4xi32>
  %c = arith.constant dense<[1, 2, 3, 4]> : tensor<4xi32>
  %e = tensor.empty() : tensor<4xi32>
  %0 = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]} ins(%a1, %c : tensor<4xi32>, tensor<4xi32>) outs(%e : tensor<4xi32>) {
  ^bb0(%x: i32, %y: i32, %o: i32):
    %z = arith.addi %x, %y : i32
    linalg.yield %z : i32
  } -> tensor<4xi32>
  %1 = shard.shard %0 to %r : tensor<4xi32>
  %2 = shard.shard %1 to %r annotate_for_users : tensor<4xi32>
  return %2 : tensor<4xi32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition))" repro.mlir; echo $?
```

## Actual behaviour

Nothing is printed, neither IR nor a diagnostic, and the exit status is 1. The same happens without `sharding-propagation` when the constant is annotated by hand (replicated or split).

## Expected behaviour

A replicated constant can be cloned as it is, as the `else` branch already does for non-tensor constants. A split non-splat constant can be sliced per device or, while that is unsupported, rejected with an error that names the op. In any case the pass should not fail silently.

## Cause

`ConstantShardingInterface::partition` returns `failure()` for every non-splat constant without emitting a diagnostic, and `partitionOperation` passes that failure up as it is.

## Notes

- Control: the same program with the splat constant `dense<5>` partitions.
- Non-splat constants are common in real inputs (biases or masks), and with no message the failure is hard to trace back to them.
