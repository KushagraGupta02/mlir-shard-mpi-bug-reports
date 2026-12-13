# C8: shard-partition asserts on every sharded tosa.matmul, as MatMulOpSharding has no partition method

Filed upstream as [#251838](https://github.com/llvm/llvm-project/issues/251838), "[fuzzer-found][MLIR][shard] shard-partition asserts on any split tosa.matmul because MatMulOpSharding has no partition method", on 2026-12-12. The issue is open as of 2026-12-13.

Fix in review: [PR #252007](https://github.com/llvm/llvm-project/pull/252007), open.

The issue has the full report, with the expected and actual output and the cause. The reproducer below is copied from it.

## Reproducer

Both data operands of `tosa.matmul` are split along the batch dimension over a grid of 2 devices, and the zero points are replicated:

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<2x4x8xf32>, %b: tensor<2x8x4xf32>, %zp: tensor<1xf32>) -> tensor<2x4x4xf32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %r = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<2x4x8xf32>
  %b1 = shard.shard %b to %s annotate_for_users : tensor<2x8x4xf32>
  %z1 = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  %0 = tosa.matmul %a1, %b1, %z1, %z1 : (tensor<2x4x8xf32>, tensor<2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x4xf32>
  %1 = shard.shard %0 to %s : tensor<2x4x4xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<2x4x4xf32>
  return %2 : tensor<2x4x4xf32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(shard-partition))" repro.mlir
```

I ran this reproducer on main 8d98de81c.
