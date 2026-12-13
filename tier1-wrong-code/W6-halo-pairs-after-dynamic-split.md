# W6: In the local type of a sharding with halos, a dynamic split dimension shifts the halo pairs of the dimensions after it

Filed upstream as [#250544](https://github.com/llvm/llvm-project/issues/250544), "[fuzzer-found][MLIR][shard] after a dynamic split dimension, shard-partition gives the next split dimension the wrong halo", on 2026-12-09. The issue is open as of 2026-12-13.

The issue has the full report, with the expected and actual output, the MPI results and the cause. The reproducer below is copied from it.

## Reproducer

A 2x2 grid splits dimension 0 over grid axis 0 with halos of 1 and 1, and dimension 1 over grid axis 1 with halos of 2 and 2. Dimension 0 is dynamic.

```mlir
#id = affine_map<(i, j) -> (i, j)>
shard.grid @g(shape = 2x2)
func.func @f(%a: tensor<?x8xf32>) -> tensor<?x8xf32> {
  %s = shard.sharding @g split_axes = [[0], [1]] halo_sizes = [1, 1, 2, 2] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<?x8xf32>
  %0 = linalg.generic {indexing_maps = [#id], iterator_types = ["parallel", "parallel"]} outs(%a1 : tensor<?x8xf32>) {
  ^bb0(%x: f32):
    %n = arith.negf %x : f32
    linalg.yield %n : f32
  } -> tensor<?x8xf32>
  %1 = shard.shard %0 to %s : tensor<?x8xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<?x8xf32>
  return %2 : tensor<?x8xf32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(shard-partition,canonicalize))" repro.mlir
```

I ran this reproducer on main 8d98de81c.
