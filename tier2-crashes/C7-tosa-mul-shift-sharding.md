# C7: sharding-propagation and shard-partition abort on every split tosa.mul, because the shift operand gets the sharding of the data operands

Filed upstream as [#251510](https://github.com/llvm/llvm-project/issues/251510), "[fuzzer-found][MLIR][shard] split tosa.mul cannot be partitioned because its shift operand gets the data operands' sharding", on 2026-12-11. The issue is open as of 2026-12-13.

The issue has the full report, with the expected and actual output and the cause. The reproducer below is copied from it.

## Reproducer

Two `tensor<8x4xi32>` operands of `tosa.mul` are split along dimension 0 over a grid of 2 devices. The shift operand is a one-element `tosa.const`:

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<8x4xi32>, %b: tensor<8x4xi32>) -> tensor<8x4xi32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<8x4xi32>
  %b1 = shard.shard %b to %s annotate_for_users : tensor<8x4xi32>
  %shift = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %0 = tosa.mul %a1, %b1, %shift : (tensor<8x4xi32>, tensor<8x4xi32>, tensor<1xi8>) -> tensor<8x4xi32>
  %1 = shard.shard %0 to %s : tensor<8x4xi32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<8x4xi32>
  return %2 : tensor<8x4xi32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition))" repro.mlir
```

I ran this reproducer on main 8d98de81c.
