# Crashes on common ops (C4, C7, C8 and C9)

These are crashes and assertion failures on ops that real inputs use often, such as linalg ops with several outputs and TOSA elementwise ops and matmuls. In the thread they were proposed to be filed after W1 to W9. C4, C7 and C8 are filed. C9 is not filed yet, and its full report is here.

The state column was last checked on 2026-12-13. [STATUS.md](../STATUS.md) has the full list.

| ID | Title | Report | Upstream issue | State |
|---|---|---|---|---|
| C4 | shard-partition asserts on a linalg op with two outputs whose reduction dimension is split | [C4-partition-two-outputs-split-reduction.md](C4-partition-two-outputs-split-reduction.md) | [#251416](https://github.com/llvm/llvm-project/issues/251416) | open |
| C7 | sharding-propagation and shard-partition abort on every split tosa.mul, because the shift operand gets the sharding of the data operands | [C7-tosa-mul-shift-sharding.md](C7-tosa-mul-shift-sharding.md) | [#251510](https://github.com/llvm/llvm-project/issues/251510) | open |
| C8 | shard-partition asserts on every sharded tosa.matmul, as MatMulOpSharding has no partition method | [C8-tosa-matmul-no-partition.md](C8-tosa-matmul-no-partition.md) | [#251838](https://github.com/llvm/llvm-project/issues/251838) | open; fix in review ([PR #252007](https://github.com/llvm/llvm-project/pull/252007), open) |
| C9 | sharding-propagation gives a broadcast (size 1) operand of a TOSA elementwise op the split of the result, and shard-partition then asserts | [C9-tosa-broadcast-operand-split.md](C9-tosa-broadcast-operand-split.md) | not filed | not filed |
