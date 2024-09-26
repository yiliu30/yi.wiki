
OneDNN INT8 OPs
```cpp
static at::Tensor linear_int8_with_onednn_weight
    /* Supported cases for binary post op:
      +-------------------+--------------+---------------+
      | Extra input dtype | Output dtype | Post op       |
      +-------------------+--------------+---------------+
      | Fp32/bf16         | fp32/bf16    | sum           |
      +-------------------+--------------+---------------+
      | Fp32/bf16         | int8         | add           |
      +-------------------+--------------+---------------+
      | int8              | fp32/bf16    | not supported |
      +-------------------+--------------+---------------+
      | int8              | int8         | sum           |
      +-------------------+--------------+---------------+
    */
// https://github.com/pytorch/pytorch/blob/5c78c6b05abc1c19dabdb2b41755e8dbf9321e61/aten/src/ATen/native/quantized/cpu/qlinear.cpp#L948-L961
// https://github.com/pytorch/pytorch/pull/123144
```