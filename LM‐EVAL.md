```bash
--log_samples --verbosity DEBUG
```

```bash
export VLLM_LOGGING_LEVEL=DEBUG
timestamp=$(date +%Y%m%d-%H%M%S)
log_file=server.$timestamp.log
model_path=/home/yiliu7/models/deepseek-ai/DeepSeek-R1
model_path=/home/yliu7/workspace/inc/3rd-party/llm-compressor/examples/quantization_non_uniform/Llama-3.2-1B-Instruct-NVFP4-FP8-Dynamic
model_path="/data5/yliu7/HF_HOME/qwen_moe_skip_lm_head"
tp_size=2
ep_size=2
VLLM_USE_STANDALONE_COMPILE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn  vllm serve $model_path \
    --max-model-len 8192 \
    --tensor-parallel-size $tp_size \
    --max-num-seqs 64 \
    --gpu-memory-utilization 0.6 \
    --dtype bfloat16 \
    --port 8688 \
    --enable-expert-parallel \
    --trust-remote-code  2>&1 | tee $log_file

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