# C12: MPIToLLVM asserts "unsupported type" on f16, bf16, i1 and index buffers

Not filed upstream.

- Component: `mlir/lib/Conversion/MPIToLLVM/MPIToLLVM.cpp`, `getDataType` of both ABIs. On main `0826adf` these are `MPICHImplTraits::getDataType` (lines 194 to 220, with `else assert(false && "unsupported type");` at line 218) and `OMPIImplTraits::getDataType` (lines 322 to 354, the same at line 346). Only f32, f64 and signless or unsigned i8, i16, i32 and i64 are mapped.
- Checked on: llvm-project main `f95203a` (2026-11-16), built with assertions, where the asserts are at lines 212 and 340. On main `0826adf` (2026-11-26) the file differed only in its `#include` lines. This has not been re-checked on current main.

## Reproducer (MPI dialect)

```mlir
module {
  func.func @f(%m: memref<4xf16>) {
    %c = mpi.comm_world : !mpi.comm
    mpi.allreduce(%m, %m, MPI_SUM, %c) : memref<4xf16>, memref<4xf16>
    return
  }
}
```

```
mlir-opt --convert-to-llvm m.mlir
```

## Actual behaviour

```
mlir-opt: mlir/lib/Conversion/MPIToLLVM/MPIToLLVM.cpp:212: virtual Value (anonymous namespace)::MPICHImplTraits::getDataType(...): Assertion `false && "unsupported type"' failed.
```

With `module <{dlti = #dlti.map<"MPI:Implementation" = "OpenMPI">}>` the Open MPI variant asserts at line 340. `memref<4xi1>`, `memref<4xbf16>` and `memref<4xindex>` assert the same way. As a control, `memref<4xi32>` lowers to a call of `MPI_Allreduce` with `ompi_mpi_int32_t`.

## Reachable from the shard pipeline

```mlir
shard.grid @g(shape = 2)
func.func @f(%a: tensor<8x4xf16>) -> tensor<8x4xf16> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %r = shard.sharding @g split_axes = [[]] : !shard.sharding
  %a1 = shard.shard %a to %s : tensor<8x4xf16>
  %a2 = shard.shard %a1 to %r annotate_for_users : tensor<8x4xf16>
  return %a2 : tensor<8x4xf16>
}
```

`shard-partition` gives an `all_gather`, and `--convert-shard-to-mpi` gives an `mpi.allgather` on `memref<4x4xf16>`. Lowering that with `--one-shot-bufferize=bufferize-function-boundaries --convert-linalg-to-loops --convert-scf-to-cf --expand-strided-metadata --lower-affine --convert-to-llvm` hits the assertion. The same happens with `i1`, `bf16` and `index` tensors, while `ui32` lowers.

## Expected behaviour

A diagnostic and a pattern failure for element types without an MPI datatype, or a mapping where one exists (`i1` as `MPI_C_BOOL` or a byte type, `index` as a 64-bit integer, `MPIX_C_FLOAT16` where the implementation provides it). Every MPI op that calls `getDataType` (send, recv, allreduce, allgather, reduce_scatter_block and others) is affected.

## Cause

The type switch ends in `assert(false)` instead of returning failure, so a verifier-valid MPI program with any other element type aborts the conversion.
