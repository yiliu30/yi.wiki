# Python

### Manual seed
```python
seed = 0
import random
random.seed(seed)
import torch
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
import numpy as np
np.random.seed(seed)
```
# Shell
### NUMA For benchmark
```bash
# specify the memory nodes from which memory should be allocated.
# OMP_NUM_THREADS=<num_threads> numactl -m <node_index> -C <start_core>-<end_core>  python main.py
OMP_NUM_THREADS=12 numactl -m 0 -C 0-11  python main.py
# allocate memory only on the current node
# OMP_NUM_THREADS=<num_threads> numactl -c -C <start_core>-<end_core>  python main.py
OMP_NUM_THREADS=12 numactl -l -C 0-11  python main.py
```