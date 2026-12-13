# C2: shard-partition asserts when a value with halos is resharded to the same split without halos

Not filed upstream.

- Component: `mlir/lib/Dialect/Shard/Transforms/Partition.cpp`, `UpdateHaloPattern::tryApply` (assertion at line 414, indexing at lines 433 to 435).
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions, with the missing `dependentDialects` of `shard-partition` added (#246375). `Partition.cpp` was unchanged on main `6e35685` (2026-11-26). The fix for #246384 ([PR #246401](https://github.com/llvm/llvm-project/pull/246401), merged since) indexes `halo_sizes` by split dimension in the same function but does not touch this assertion. This has not been re-checked on current main.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<8x4xi32>) -> tensor<8x4xi32> {
  %h = shard.sharding @g split_axes = [[0]] halo_sizes = [1, 1] : !shard.sharding
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %a1 = shard.shard %a to %h : tensor<8x4xi32>
  %a2 = shard.shard %a1 to %s annotate_for_users : tensor<8x4xi32>
  return %a2 : tensor<8x4xi32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(shard-partition))" repro.mlir
```

Such a reshard does not have to be written by hand. `sharding-propagation` produces it as soon as a value with halos feeds an elementwise op, because the sharding it chooses for the op's operands carries no halos:

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<8xf32>) -> tensor<8xf32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %h = shard.sharding @g split_axes = [[0]] halo_sizes = [1, 1] : !shard.sharding
  %a1 = shard.shard %a to %s : tensor<8xf32>
  %a2 = shard.shard %a1 to %h annotate_for_users : tensor<8xf32>
  %e = tensor.empty() : tensor<8xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]} ins(%a2 : tensor<8xf32>) outs(%e : tensor<8xf32>) {
  ^bb0(%x: f32, %o: f32):
    %y = arith.addf %x, %x : f32
    linalg.yield %y : f32
  } -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition))" repro2.mlir
```

After `sharding-propagation` the generic's input is annotated with `split_axes = [[0]]` and no halos, so the partitioner has to reshard from `[[0]] halo_sizes = [1, 1]` to `[[0]]`.

## Actual behaviour

Both inputs abort:

```
mlir-opt: mlir/lib/Dialect/Shard/Transforms/Partition.cpp:414: virtual std::optional<std::tuple<TypedValue<ShapedType>, Sharding>> mlir::shard::UpdateHaloPattern::tryApply(ImplicitLocOpBuilder &, GridOp, int64_t, const Sharding &, const Sharding &, ShapedType, TypedValue<ShapedType>): Assertion `srcHaloSizes.empty() || srcHaloSizes.size() == tgtHaloSizes.size()' failed.
```

## Expected behaviour

Dropping halos is the simplest halo change. Each device keeps its core, `tensor.extract_slice %arg0[1, 0] [4, 4] [1, 1] : tensor<6x4xi32> to tensor<4x4xi32>`, and no communication is needed.

## Cause

`UpdateHaloPattern` applies whenever the split axes are equal and the halo sizes differ. An empty `halo_sizes` on the target differs from `[1, 1]`, so the pattern runs, but its body assumes that the target has halo sizes. After the assertion it reads `tgtHaloSizes[i * 2]` and `tgtHaloSizes[i * 2 + 1]` of an empty array, which is an out-of-bounds read without assertions. Treating a missing `halo_sizes` as all zeros in `UpdateHaloPattern` (and skipping the `shard.update_halo` when every target halo is zero) would cover it.

## Notes

- Control: adding halos (`[[0]]` to `[[0]] halo_sizes = [1, 2]`) partitions to `tensor.insert_slice` plus `shard.update_halo`, and that program gives the right halos under `mpirun` (Open MPI 4.1.6) after `--convert-shard-to-mpi`.
- In 480 generated halo programs this assertion fired 127 times. It fired on every reshard from a halo sharding to a halo-free one and on every program that computes on a value with halos when `sharding-propagation` runs first, apart from 3 where the assertion of #246384 fired earlier.
