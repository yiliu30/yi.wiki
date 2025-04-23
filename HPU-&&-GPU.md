### HPU Profiler

```bash

export HABANA_PROFILE=1
export HABANA_PROFILE_WRITE_HLTV=1
export GRAPH_VISUALIZATION=1
hl-prof-config --use-template profile_api_with_nics --fuser on --trace-analyzer on --trace-analyzer-xlsx on
#  hl-prof-config --gaudi2
hl-prof-config --gaudi2
hl-prof-config   -o  ./new_trace_results_decode_32_640_t
```

### How to Accurately Time CUDA Kernels in Pytorch
- https://www.speechmatics.com/company/articles-and-news/timing-operations-in-pytorch