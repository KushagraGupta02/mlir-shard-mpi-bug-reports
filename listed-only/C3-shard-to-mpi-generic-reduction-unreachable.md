# C3: convert-shard-to-mpi reaches llvm_unreachable on an all_reduce with reduction = generic, which shard-partition emits for maxnumf and minnumf

Not filed upstream.

- Component: `mlir/lib/Conversion/ShardToMPI/ShardToMPI.cpp`, `getMPIReductionOp` (`default: llvm_unreachable("Unknown/unsupported reduction kind")`, line 508), used by `ConvertAllReduceOp` and `ConvertReduceScatterOp`. The `generic` kind comes from `getReductionKind` in `mlir/lib/Dialect/Linalg/Extensions/ShardingInterfaceImpl.cpp`, which has `// TODO: handle maxnumf and minnumf.` and then `.Default(... ReductionKind::Generic)`.
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions, with the missing `dependentDialects` of `shard-partition` added (#246375). Both files were unchanged on main `6e35685` (2026-11-26). This has not been re-checked on current main.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<4x8xf32>) -> tensor<4xf32> {
  %s = shard.sharding @g split_axes = [[], [0]] : !shard.sharding
  %r = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<4x8xf32>
  %z = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<4xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<4xf32>) -> tensor<4xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i)>], iterator_types = ["parallel", "reduction"]} ins(%a1 : tensor<4x8xf32>) outs(%f : tensor<4xf32>) {
  ^bb0(%x: f32, %o: f32):
    %y = arith.maxnumf %x, %o : f32
    linalg.yield %y : f32
  } -> tensor<4xf32>
  %1 = shard.shard %0 to %r : tensor<4xf32>
  %2 = shard.shard %1 to %r annotate_for_users : tensor<4xf32>
  return %2 : tensor<4xf32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition,canonicalize))" repro.mlir | mlir-opt --convert-shard-to-mpi
```

The op alone is enough:

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<4xf32>) -> tensor<4xf32> {
  %r = shard.all_reduce %a on @g grid_axes = [0] reduction = generic : tensor<4xf32> -> tensor<4xf32>
  return %r : tensor<4xf32>
}
```

## Actual behaviour

`shard-partition` succeeds and combines the partial maxima with

```mlir
%all_reduce = shard.all_reduce %4 on @g grid_axes = [0] reduction = generic : tensor<4xf32> -> tensor<4xf32>
```

The devices other than the first start from the neutral element of `maxnumf`, NaN, which is right. `--convert-shard-to-mpi` then aborts:

```
Unknown/unsupported reduction kind
UNREACHABLE executed at mlir/lib/Conversion/ShardToMPI/ShardToMPI.cpp:508!
```

In a build without assertions `llvm_unreachable` is undefined behaviour.

## Expected behaviour

`--convert-shard-to-mpi` reports an error for reduction kinds it cannot lower. The pattern can return `op.emitError(...)`, as it already does for unsupported shapes. It would also help if `shard-partition` refused, with a diagnostic, to split a reduction whose combiner maps to `generic`, since nothing downstream can lower the resulting collective. A plain mapping of `maxnumf` and `minnumf` to `Max` and `Min` would not be right either, because `MPI_MAX` and `MPI_MIN` do not implement the NaN handling of `maxnumf` and `minnumf` (compare #246383 for `maximumf` and `minimumf`).

## Cause

`getMPIReductionOp` has no case for `ReductionKind::Generic` and ends in `llvm_unreachable` instead of a failure, while the Linalg sharding model maps `maxnumf` and `minnumf` combiners to `Generic`.

## Notes

- `arith.minnumf` behaves the same. In generated row and column reductions, all 13 `maxnumf` and `minnumf` reductions over a split dimension crashed `--convert-shard-to-mpi` this way.
