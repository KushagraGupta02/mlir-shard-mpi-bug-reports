# C5: convert-shard-to-mpi crashes on a sharding with sharded_dims_offsets and an unsplit dimension, which is the example from the shard.sharding docs

Not filed by me. Someone else reported the same crash as [#247579](https://github.com/llvm/llvm-project/issues/247579) (open on 2026-12-13), and [PR #247957](https://github.com/llvm/llvm-project/pull/247957) by another contributor proposes a fix (open on 2026-12-13).

- Component: `mlir/lib/Conversion/ShardToMPI/ShardToMPI.cpp`, `ConvertShardingOp::matchAndRewrite` (lines 194 to 235).
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions, with the missing `dependentDialects` of `shard-partition` added (#246375). `ShardToMPI.cpp` was unchanged on main `6e35685` (2026-11-26). This has not been re-checked on current main.

## Reproducer

The sharding is the last example in the `shard.sharding` documentation (`ShardOps.td`: "The shards of the devices will have the following shapes: [4x2, 4x3, 4x4, 4x5]").

```mlir
shard.grid @grid1d_4(shape = 4)
func.func @f(%d: index) -> index {
  %sharding4 = shard.sharding @grid1d_4 split_axes = [[], [0]] sharded_dims_offsets = [0, 2, 5, 9, 14] : !shard.sharding
  %sh:2 = shard.shard_shape dims = [4, 14] sharding = %sharding4 device = [%d] : index, index
  return %sh#1 : index
}
```

```
mlir-opt --convert-shard-to-mpi repro.mlir
```

`shard-partition` creates this situation by itself for any computation on such a tensor. For a `tensor.empty` with that sharding it emits `shard.shard_shape dims = [4, 14] sharding = %sharding ...` and `tensor.empty(%shard_shape#1) : tensor<4x?xf32>`, and the conversion of that output crashes the same way.

## Actual behaviour

`mlir-opt` dies with a segmentation fault in the conversion of `shard.sharding`. This is the part of the stack dump that was kept:

```
Stack dump:
0.	Program arguments: mlir-opt --convert-shard-to-mpi repro.mlir
...
11 mlir-opt ... mlir::ConversionPattern::dispatchTo1To1<mlir::OpConversionPattern<mlir::shard::ShardingOp>, mlir::shard::ShardingOp>(...)
```

With the unsplit dimension last (`split_axes = [[0], []] sharded_dims_offsets = [0, 3, 5]`) the assertion `idx < size()` in `SmallVector::operator[]` fires instead.

## Expected behaviour

The sharding converts, with one row of offsets per split dimension.

## Cause

`ConvertShardingOp` walks the offsets with

```cpp
for (auto [i, axes] : llvm::enumerate(splitAxes)) {
  int64_t splitSize = collectiveProcessGroupSize(axes.asArrayRef(), gridOp.getShape());
  ++splitSize; // add one for the total size
  ArrayRef<Value> values(&offsets[curr], splitSize);
  ...
  curr += splitSize;
}
```

For an unsplit dimension `collectiveProcessGroupSize` of no axes is 1, so the loop consumes two offsets that do not exist. `sharded_dims_offsets` holds values for split dimensions only (`ShardOps.td`: "For each sharded tensor dimension ..."). The verifier, `shardShape` in `ShardOps.cpp` and `ConvertShardShapeOp` in the same file all skip unsplit dimensions. Here the loop builds an `ArrayRef` of 2 values from the 5 offsets for dimension 0 and then one of 5 values starting at offset 2 for dimension 1, which runs past the end. The rows are also inserted at row `i` (the tensor dimension) of a tensor with `nSplits` rows. Skipping dimensions whose split axes are empty and using a separate row counter, as `ConvertShardShapeOp` does with `pos`, would fix it.

## Notes

- Control: `split_axes = [[0]] sharded_dims_offsets = [0, 3, 5]` converts, and the `shard.shard_shape` lowering returns the right per-device sizes.
- In 360 generated programs with uneven shardings, 64 crashed here. These were the ones with an empty entry in `split_axes` in which a `tensor.empty`, and with it `shard.shard_shape`, carries the sharding.
