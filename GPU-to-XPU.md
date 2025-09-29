```bash
ZE_AFFINITY_MASK=3 bash run_xpu.py 
ONEAPI_DEVICE_SELECTOR=level_zero:0

sudo xpu-smi dump -d 0,1,2,3,4,5,6,7 -m 0,5,18,9
# sudo !!!

```