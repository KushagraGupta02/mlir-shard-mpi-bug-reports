# C10: shard-partition on a function with several blocks either aborts ("operation destroyed but still has uses") or emits a broken CFG

Not filed upstream.

- Component: `mlir/lib/Dialect/Shard/Transforms/Partition.cpp` (line numbers from main `0826adf`). `partitionFuncOp` (lines 835 to 880) collects the blocks that contain a `shard.shard` (841 to 846), partitions each into a new block, erases the old blocks (856 to 858) and sets the function type from the arguments of `front()` (875). `partitionBlock` (804 to 832) creates the new block at the end of the region (`builder.createBlock(block.getParent(), {}, ...)`, 814 and 815) and never records the old-to-new block mapping in `partitionMap`, so cloned branches keep pointing at the old blocks. `sharding-propagation` rejects such functions (`"only one block is supported!"`, `ShardingPropagation.cpp` line 377), but `shard-partition` has no such check.
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions. `Partition.cpp` was byte-identical on main `0826adf` (2026-11-26). This has not been re-checked on current main.

## Reproducer 1 (abort)

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<8xf32>) -> tensor<8xf32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %a1 = shard.shard %a to %s : tensor<8xf32>
  cf.br ^bb1
^bb1:
  %a2 = shard.shard %a1 to %s annotate_for_users : tensor<8xf32>
  return %a2 : tensor<8xf32>
}
```

```
mlir-opt --pass-pipeline="builtin.module(func.func(shard-partition))" cf4.mlir
```

## Actual behaviour 1

```
cf4.mlir:4:9: error: 'shard.shard' op operation destroyed but still has uses
cf4.mlir:7:9: note: - use: %0 = "shard.shard"(<<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>) <{annotate_for_users}> ...
LLVM ERROR: operation destroyed but still has uses
```

Any value or `shard.sharding` that is defined in one annotated block and used in another annotated block does this. The sharding op usually lives in the entry block, so in practice this hits every function with annotations in two blocks.

## Reproducer 2 (invalid IR)

```mlir
#id = affine_map<(i) -> (i)>
shard.grid @g(shape = 2)
func.func @f(%a: tensor<8xf32>) -> tensor<8xf32> {
  %s = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %s annotate_for_users : tensor<8xf32>
  %0 = linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]} outs(%a1 : tensor<8xf32>) {
  ^bb0(%x: f32):
    %n = arith.negf %x : f32
    linalg.yield %n : f32
  } -> tensor<8xf32>
  %1 = shard.shard %0 to %s : tensor<8xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<8xf32>
  cf.br ^bb1(%2 : tensor<8xf32>)
^bb1(%y: tensor<8xf32>):
  return %y : tensor<8xf32>
}
```

The command is the same as for reproducer 1.

## Actual behaviour 2

The pass fails with `error: entry block of region may not have predecessors`. With `--mlir-print-ir-after-failure`, the unannotated `^bb1` is now the first block, so the function's entry is `return %arg0`. The partitioned former entry block is last, has no predecessors and branches back to it.

## Expected behaviour

Either every block is partitioned and the successors are remapped (`partitionMap.map(&block, newBlock)`, keeping the block order), or functions with more than one block are rejected with a diagnostic, as `sharding-propagation` does.

## Cause

`partitionFuncOp` rebuilds the region block by block without a block mapping and appends each new block at the end. Erasing an old block destroys values and sharding ops that blocks partitioned later still use, and unannotated blocks that stay move to the front of the region.
