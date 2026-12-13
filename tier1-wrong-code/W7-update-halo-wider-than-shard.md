# W7: update_halo is lowered to an exchange with direct neighbours only, so a halo wider than a shard gets uninitialised data

Filed upstream as [#250636](https://github.com/llvm/llvm-project/issues/250636), "[fuzzer-found][MLIR][shard] convert-shard-to-mpi fills a halo wider than the neighbouring shard with data that was never received", on 2026-12-09. The issue is open as of 2026-12-13.

The issue has the full report, with the expected and actual output, the MPI results and the cause. The reproducer below is copied from it.

## Reproducer

A 1-D grid of 4 devices splits a `tensor<8xi32>`, so each device owns 2 elements, and the result asks for a low halo of 3:

```mlir
shard.grid @g(shape = 4)
func.func @f(%a: tensor<8xi32>) -> tensor<8xi32> {
  %s = shard.sharding @g split_axes = [[0]] : !shard.sharding
  %h = shard.sharding @g split_axes = [[0]] halo_sizes = [3, 0] : !shard.sharding
  %a1 = shard.shard %a to %s : tensor<8xi32>
  %a2 = shard.shard %a1 to %h annotate_for_users : tensor<8xi32>
  return %a2 : tensor<8xi32>
}
```

`shard-partition` accepts it and gives

```mlir
module {
  shard.grid @g(shape = 4)
  func.func @f(%arg0: tensor<2xi32>) -> tensor<5xi32> {
    %0 = tensor.empty() : tensor<5xi32>
    %inserted_slice = tensor.insert_slice %arg0 into %0[3] [2] [1] : tensor<2xi32> into tensor<5xi32>
    %1 = shard.update_halo %inserted_slice on @g split_axes = [[0]] halo_sizes = [3, 0] : tensor<5xi32>
    return %1 : tensor<5xi32>
  }
}
```

and this partitioned IR is the reproducer for the lowering:

```
mlir-opt --convert-shard-to-mpi partitioned.mlir
```

I ran this reproducer on main 8d98de81c. On this exact input, `mlir-opt --pass-pipeline="builtin.module(func.func(sharding-propagation,shard-partition,canonicalize))"` stops with "tensor.empty created with unregistered dialect", which is #246375 (open fix #246398). I got the partitioned IR above by adding an unused `tensor.empty` to the input, so that the tensor dialect is loaded, and running `canonicalize` before `sharding-propagation` to remove it again.
