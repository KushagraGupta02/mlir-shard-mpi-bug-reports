# V1: convert-shard-to-mpi lowers update_halo on a dynamically shaped tensor by querying dimension kDynamic, and dynamic halo sizes give invalid IR

Not filed upstream.

- Component: `mlir/lib/Conversion/ShardToMPI/ShardToMPI.cpp`, `ConvertUpdateHaloOp::matchAndRewrite`, line 984 (`memref::DimOp::create(rewriter, loc, array, s)`) and lines 1094 to 1103 (`doSendRecv`).
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions, with the missing `dependentDialects` of `shard-partition` added (#246375). `ShardToMPI.cpp` was unchanged on main `6e35685` (2026-11-26). This has not been re-checked on current main.
- MPI runs: upstream `--convert-shard-to-mpi` and MPI-to-LLVM, `llc` at -O0 and -O2, under `mpirun` (Open MPI 4.1.6) on one Linux x86-64 host. For Open MPI the emitted LLVM IR was patched for #246376 and #246378.

## Reproducer 1 (dynamic dimension)

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<3x?xi32>) -> tensor<3x?xi32> {
  %r = shard.update_halo %a on @g split_axes = [[], [0]] halo_sizes = [1, 1] : tensor<3x?xi32>
  return %r : tensor<3x?xi32>
}
```

```
mlir-opt --convert-shard-to-mpi repro1.mlir
```

## Actual behaviour 1

The pattern reads the extent of a dynamic dimension with

```cpp
auto s = dstShape[i];
if (ShapedType::isDynamic(s))
  shape[i] = memref::DimOp::create(rewriter, loc, array, s).getResult();
```

It passes the size `s` (that is `ShapedType::kDynamic`) where the dimension index `i` is meant. The output contains

```mlir
%c-9223372036854775808 = arith.constant -9223372036854775808 : index
%dim = memref.dim %0, %c-9223372036854775808 : memref<3x?xi32>
```

which is undefined behaviour (index out of range). After lowering to LLVM it happens to read the size of dimension 0, and all send and receive offsets of the halo exchange are computed from this value. Under `mpirun` on 2 ranks, each holding a `3x6` block (one halo column on each side of a `3x4` core of a global `3x8` tensor), 9 of 36 cells are wrong. The received halo columns are written into the core (rank 0, row 0, column 2 holds 5 where 2 is required) and the upper halo is never filled (rank 0, column 5 stays at its initial value). The result is the same at -O0 and -O2. With a static `tensor<3x6xi32>` the same exchange is right (0 of 36 wrong). For a dynamic dimension 0 the bug happens to be harmless at run time, since the out-of-range query returns the size of dimension 0.

## Reproducer 2 (dynamic halo sizes)

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: memref<8x4xi32>, %h: i64) -> memref<8x4xi32> {
  %r = shard.update_halo %a on @g split_axes = [[0]] halo_sizes = [%h, 1] : memref<8x4xi32>
  return %r : memref<8x4xi32>
}
```

```
mlir-opt --convert-shard-to-mpi repro2.mlir
```

## Actual behaviour 2

```
error: 'arith.cmpi' op requires all operands to have the same type
note: see current operation: %19 = "arith.cmpi"(%7, %4) <{predicate = 4 : i64}> : (index, i32) -> i1
```

## Expected behaviour

1. The extent is queried with `memref::DimOp::create(rewriter, loc, array, i)`.
2. Dynamic halo sizes are compared in one type, for example by materialising the static ones as `index` and comparing against an `index` zero.

## Cause

The first case passes the size instead of the dimension index to `memref::DimOp::create`. In the second case the dynamic halo sizes are cast to `index` near the top of the pattern, but `doSendRecv` compares them with `zero`, an `i32` constant (`arith.CmpIOp::create(..., sgt, haloSz, zero)`). Static halo sizes are materialised as `i32` there and dynamic ones are not.

## Notes

- The op definition allows dynamic shapes and dynamic halo sizes, and `shard.sharding` documents `?` halo sizes. The existing tests of the lowering use static shapes and static halo sizes only.
