### sycl
```bash


sudo gpasswd -a ${USER} render
newgrp render

# @yu recommends 
# sudo usermod -aG render,video $USER

- dump utilization
sudo xpu-smi dump -d 0,1,2,3 -m 18

https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md
Verify installation and environment
source /opt/intel/oneapi/setvars.sh
sycl-ls


xpu-smi ps -h
xpu-smi ps

```

```bash
ZE_AFFINITY_MASK=3 bash run_xpu.py 
ONEAPI_DEVICE_SELECTOR=level_zero:0

sudo xpu-smi dump -d 0,1,2,3,4,5,6,7 -m 0,5,18,9
# sudo !!!

```