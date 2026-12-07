# Provenance

- [model_source.json](model_source.json): source commit and hashes for the copied current model components/tests. The batching test excerpt is explicitly attributed with source line ranges.
- [upstream_sources.json](upstream_sources.json): pinned external project revisions and observed document hashes.
- [package_manifest.json](package_manifest.json): SHA256 and byte count for every curated file except the manifest itself. Verify with `python helper_scripts/verify_snapshot.py`.
- [../results/completion.json](../results/completion.json): four completed training endpoints, validation/capped report jobs and independent observer result. It explicitly excludes full uncapped TEST completion.
- Per-cohort `results/*/provenance.json`: original completed report identity and byte-for-byte exported CSV hashes.
- [../model_weights/checkpoints.json](../model_weights/checkpoints.json): parent checkpoint identities, exported FP32 tensor hashes and bitwise export checks.

The package preserves only the latest completed scientific snapshot. Historical repairs, failed diagnostics, full image statistics and original large arrays remain archived. No report figures or image galleries are included.

Environment evidence and installed-version snapshots are documented in [environments](../environments/README.md).
