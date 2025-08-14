```bash
# Check the current core file target path
cat /proc/sys/kernel/core_pattern

# Got the core dump file
# 1) Unlimite the core file size 
ulimit -c unlimited
# 2) May need redirect it
echo "/tmp/core_%e.%p" | sudo tee /proc/sys/kernel/core_pattern

# Dive into the core file
gdb python core.xxx
bt
```


### Illegal Memory Access

- https://blog.vllm.ai/2025/08/11/cuda-debugging.html
```bash
CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_COREDUMP_SHOW_PROGRESS=1 \
CUDA_COREDUMP_GENERATION_FLAGS='skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory' \
CUDA_COREDUMP_FILE="cuda_coredump_%h.%p.%t" 
```