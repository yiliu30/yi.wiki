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


```bash
# Custom function to search files by partial name and content (case-insensitive)
find_files() {
    if [ $# -ne 2 ]; then
        echo "Usage: find_files <partial-filename> <content-pattern>"
        return 1
    fi
    find . -type f -iname "*$1*" -exec grep -i -l "$2" {} +
}

```

```bash
ENABLE_EXPERIMENTAL_FLAGS=1 PRINT_FILE_AND_LINE=1  LOG_LEVEL_PASS_MANAGER=1  LOG_LEVEL_DATA_TYPES=0 HABANA_LOGS=.habana_logs408-dtype  GRAPH_VISUALIZATION=1    ENABLE_GVD=1   python test_remove_dq_q.py
```