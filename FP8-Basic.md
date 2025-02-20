### `scale` and `scale_inv`
```bash
input_bf16 = input_fp8 * input_scale
input_fp8 = input_bf16 / input_scale = input_bf16 * input_scale_inv
```