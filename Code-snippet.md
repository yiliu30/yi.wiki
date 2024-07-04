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

# conda

- Update g++/gcc
```bash
# update g++/gcc
conda install -c conda-forge cxx-compiler
```

- conda replacement
```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh
```

# Shell
### Some useful alias

```bash
gitrmb() {
  # Loop through all provided branch names
  for branch in "$@"
  do
    # Try to delete the local branch
    if git branch -d "$branch" 2>/dev/null; then
      echo "Successfully deleted local branch: $branch"
    else
      # If the branch was not merged, force delete it
      if git branch -D "$branch" 2>/dev/null; then
        echo "Forcefully deleted local branch: $branch"
      else
        echo "Failed to delete local branch: $branch"
      fi
    fi

    # Try to delete the remote branch
    if git push origin --delete "$branch" 2>/dev/null; then
      echo "Successfully deleted remote branch: $branch"
    else
      echo "Failed to delete remote branch or branch does not exist remotely: $branch"
    fi
  done
}

alias condact='conda activate '
alias p='python 
alias exportpath='export PYTHONPATH=$PYTHONPATH:$PWD'

```


### NUMA For benchmark
```bash
OMP_NUM_THREADS=24 numactl -l -C 0-11,24-35  python main.py
# specify the memory nodes from which memory should be allocated.
# OMP_NUM_THREADS=<num_threads> numactl -m <node_index> -C <start_core>-<end_core>  python main.py
OMP_NUM_THREADS=12 numactl -m 0 -C 0-11  python main.py
# allocate memory only on the current node
# OMP_NUM_THREADS=<num_threads> numactl -c -C <start_core>-<end_core>  python main.py
OMP_NUM_THREADS=12 numactl -l -C 0-11  python main.py
```

### taskset
```bash
taskset -c 0-11 python xxx
```

### Benckmark LLMs
- Tokens/second
https://github.com/casper-hansen/AutoAWQ/blob/main/examples/benchmark.py

```bash
def generate_torch(model, input_ids, n_generate):
    context_time = 0
    generate_time = []

    with torch.inference_mode():
        for i in range(n_generate):
            if DEVICE != "cpu":
                torch.cuda.synchronize()
            start = time.time()

            if i == 0:
                # prefill context
                inputs = torch.as_tensor(input_ids, device=next(model.parameters()).device)
            else:
                # decode tokens
                inputs = torch.as_tensor(token, device=next(model.parameters()).device)

            out = model(inputs, use_cache=True)

            if DEVICE != "cpu":
                torch.cuda.synchronize()
            token = out[0][:, -1].max(1)[1].unsqueeze(1)

            if i == 0:
                context_time += time.time() - start
            else:
                generate_time.append(time.time() - start)

    return context_time, generate_time
```