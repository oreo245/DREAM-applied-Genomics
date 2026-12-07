# Example outputs

`python dream_results.py` prints a Markdown table from the completed capped-TEST CSV. Use `--format json` or `--format csv` for a machine-readable view:

```bash
python dream_results.py --scope capped-test-12 --format csv > outputs/capped_scores.csv
```

`examples/inspect_adapter.py` prints model identity and parameter counts. `examples/inspect_bridge.py` prints the shape/finite status of a synthetic conditioning vector. These commands produce no images or graphs and perform no training or target scoring.

Scientific results live in [results](../results/README.md). Original large predictions and immutable receipts remain in the preserved research archive for later full-TEST reuse.
