```bash
--log_samples --verbosity DEBUG
```

```bash
model_path="/dataset/auto-round/qwen_moe/"
taskname=gsm8k
timestamp=$(date +%Y%m%d_%H%M%S)
output_log_file_name="${taskname}_${timestamp}"
 HF_ALLOW_CODE_EVAL=1 lm_eval \
    --model hf \
    --tasks $taskname \
    --model_args "pretrained=$model_path,max_length=8192", \
    --batch_size auto \
    --limit 32 \
    --confirm_run_unsafe_code \
    --gen_kwargs="max_length=8192,max_gen_toks=2048" \
    --trust_remote_code \
    --output_path $output_log_file_name 2>&1 | tee "${output_log_file_name}.out"
```