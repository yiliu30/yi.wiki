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
LOG_LEVEL_PASS_MANAGER=1  LOG_LEVEL_DATA_TYPES=0 HABANA_LOGS=.habana_logs408-dtype  GRAPH_VISUALIZATION=1   ENABLE_EXPERIMENTAL_FLAGS=1 ENABLE_GVD=1   python test_remove_dq_q.py
```