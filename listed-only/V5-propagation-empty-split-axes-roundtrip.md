# V5: sharding-propagation prints `split_axes = []` for 0-d tensors, which the parser rejects

Not filed upstream. There is no crash and no wrong code, but the textual output of the pass cannot be read back. That breaks any pipeline that prints between passes, such as piped `mlir-opt` runs, reproducers and `--mlir-print-ir-after-all` dumps.

- Component: `Shard_GridAxesArrayAttr` in `mlir/include/mlir/Dialect/Shard/IR/ShardBase.td` (lines 83 to 92 on main `0826adf`), with ``assemblyFormat = "`[` $axes `]`"`` over an `ArrayRefParameter<"GridAxesAttr">` (line 86). The generated printer writes an empty array as `[]`, and the generated parser requires at least one element. `sharding-propagation` builds such a sharding for 0-d operands and results (a `ShardingOption` with no axes).
- Checked on: llvm-project main `f95203a` (2026-11-16). On main `0826adf` (2026-11-26), `ShardBase.td` had changed only in the dialect registration flags, and the attribute definition was the same. This has not been re-checked on current main.

## Reproducer

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<8xf32>, %b: tensor<8xf32>, %o: tensor<f32>) -> tensor<f32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<8xf32>
  %b1 = shard.shard %b to %s annotate_for_users : tensor<8xf32>
  %0 = linalg.dot ins(%a1, %b1 : tensor<8xf32>, tensor<8xf32>) outs(%o : tensor<f32>) -> tensor<f32>
  return %0 : tensor<f32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation))" dot.mlir | mlir-opt
```

## Actual behaviour

The first command prints

```mlir
%sharding_1 = shard.sharding @g split_axes = [] : !shard.sharding
%sharding_annotated_2 = shard.shard %arg2 to %sharding_1 annotate_for_users : tensor<f32>
```

and the second fails:

```
<stdin>:7:51: error: expected '['
<stdin>:7:51: error: custom op 'shard.sharding' failed to parse Shard_GridAxesArrayAttr parameter 'axes' which is to be a `::llvm::ArrayRef<GridAxesAttr>`
```

The generic form (`split_axes = #shard<axisarray[]>`, from `--mlir-print-op-generic`) fails the same way.

## Expected behaviour

The printer and the parser agree. Either the parser accepts `[]`, or the empty list is printed in a form the parser takes.

## Cause

The declarative format of the array parameter has no empty case on the parse side, while the IR can hold an empty array, and propagation creates one for every 0-d tensor it annotates.

## Notes

- Partitioning in the same process is fine. `sharding-propagation,shard-partition` on this input runs, and the result is right under MPI on 2 ranks.
