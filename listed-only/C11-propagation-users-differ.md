# C11: sharding-propagation asserts when the users of a value are annotated differently

Not filed upstream.

- Component: `mlir/lib/Dialect/Shard/Interfaces/ShardingInterface.cpp`, `shard::getSharding(OpResult)` (lines 109 to 150 on main `25d02b8`). For a result without a defining annotation it collects the `annotate_for_users` shard ops of all users and asserts at line 143 that they are all equal (`shardForDef == shardOps[i].getSharding() && "only support all shard ops have the same grid sharding attr"`, marked TODO). It is reached from `ShardingPropagation.cpp` line 298.
- Checked on: an llvm-project main build with assertions. The file was unchanged between `f95203a` (2026-11-16) and `25d02b8` (2026-11-28). This has not been re-checked on current main.

## Reproducer

An unannotated `linalg.elementwise <exp>` result is read by one op through two `annotate_for_users` shard ops (`[[0]]` and `[[], [0]]`).

```mlir
// One unannotated result read by two ops; the users' annotations differ.
shard.grid @g(shape = 2)
func.func @f(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %s0 = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %s1 = shard.sharding @g split_axes = [[], [0]] : !shard.sharding
  %e = tensor.empty() : tensor<4x4xf32>
  %y = linalg.elementwise <exp> ins(%arg0 : tensor<4x4xf32>) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
  %u0 = shard.shard %y to %s0 annotate_for_users : tensor<4x4xf32>
  %u1 = shard.shard %y to %s1 annotate_for_users : tensor<4x4xf32>
  %e2 = tensor.empty() : tensor<4x4xf32>
  %z = linalg.elementwise <add> ins(%u0, %u1 : tensor<4x4xf32>, tensor<4x4xf32>) outs(%e2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %z : tensor<4x4xf32>
}
```

```
mlir-opt --pass-pipeline='builtin.module(func.func(sharding-propagation))' prop_users_differ.mlir
```

## Actual behaviour

`mlir-opt` exits with status 134 on the assertion in `getSharding(OpResult)` described above.

## Expected behaviour

Propagation picks a sharding for the definition (or leaves it unannotated) and the users get reshards, or the pass emits a diagnostic. The documentation of `shard.shard` describes `annotate_for_users` as the sharding "for specific users" and lists forms that are undefined, and this one is not among them.

## Cause

When several users carry `annotate_for_users` shardings and the definition has none, `getSharding(OpResult)` has no rule to reconcile them and asserts that they are equal. The propagation pass creates exactly this situation for values with several users.

## Notes

- The input does not have to be written by hand. A generated attention block with a layer norm, with only the arguments, one intermediate value and the result annotated, aborts the same way. Propagation itself gives the users of the attention input (three projections and the residual add) different operand shardings and then revisits the definition.
- In a small run of generated model programs with annotations only on a few values, 5 of 12 programs hit this assertion.
