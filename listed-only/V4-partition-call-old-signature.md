# V4: after shard-partition, a call to a partitioned function keeps the callee's old argument types, so the module fails to verify

Not filed upstream. This may be read as "calls are not supported". The point of the report is that the pass output is invalid IR rather than a diagnostic.

- Component: `mlir/lib/Dialect/Shard/Transforms/Partition.cpp` (line numbers from main `0826adf`). `Partition` is a function pass (`runOnOperation`, lines 884 to 894), and `partitionFuncOp` rewrites the callee's signature to local types (lines 860 to 877). A `func.call` has no sharding interface and is cloned unchanged (`partitionFullyReplicatedOperation`, `ShardingInterface.cpp` line 543), so nothing updates the call site.
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions. The files were byte-identical on main `0826adf` (2026-11-26). This has not been re-checked on current main.

## Reproducer

```mlir
#id = affine_map<(i) -> (i)>
shard.grid @g(shape = 2)
func.func @callee(%a: tensor<8xf32>) -> tensor<8xf32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<8xf32>
  %0 = linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]} outs(%a1 : tensor<8xf32>) {
  ^bb0(%x: f32):
    %n = arith.negf %x : f32
    linalg.yield %n : f32
  } -> tensor<8xf32>
  %1 = shard.shard %0 to %s : tensor<8xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<8xf32>
  return %2 : tensor<8xf32>
}
func.func @f(%a: tensor<8xf32>) -> tensor<8xf32> {
  %s = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<8xf32>
  %0 = func.call @callee(%a1) : (tensor<8xf32>) -> tensor<8xf32>
  %1 = shard.shard %0 to %s : tensor<8xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<8xf32>
  return %2 : tensor<8xf32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(shard-partition,canonicalize))" cf1b.mlir
```

## Actual behaviour

```
cf1b.mlir:18:8: error: 'func.call' op operand type mismatch: expected operand type 'tensor<4xf32>', but provided 'tensor<8xf32>' for operand number 0
```

`@callee` becomes `(tensor<4xf32>) -> tensor<4xf32>`, while the caller still passes and expects `tensor<8xf32>`.

## Expected behaviour

Either the pass reshards at the call boundary (the caller's replicated value to the callee's split argument and back), or it emits a diagnostic that calls to sharded functions are not supported.

## Cause

Partitioning is per function, and the call op is treated as a replicated op without a sharding interface, so the callee's new signature and the call site drift apart.

## Notes

- With the call operand annotated as split instead (`split_axes = [[0]]` in `@f`), the pass aborts in `partitionFullyReplicatedOperation` (`areValuesCompatibleWithFullReplicationShardings`), and so does an `scf.for` whose `iter_args` operand is split. This is the same assertion that C7 ([#251510](https://github.com/llvm/llvm-project/issues/251510)) shows. `sharding-propagation` reports `'func.call' op sharding interface is not implemented` and `'scf.for' op sharding interface is not implemented` for these two inputs.
