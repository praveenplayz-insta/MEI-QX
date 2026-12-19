# Legacy Kaggle notebooks (not used by the active project)

These notebooks are retained for historical reference only. **MEI-QX specialist training is now GitHub-only.** Do not start these notebooks for current project training.

Use the GitHub Actions workflows documented in [training/README.md](../training/README.md):
- `.github/workflows/cpu-specialist-training.yml` for the Coding Specialist.
- `.github/workflows/reviewer-cpu-specialist-training.yml` for the separate Code Reviewer Specialist.

Both workflows use resumable CPU LoRA training, save recovery artifacts, and publish completed adapters as separate GitHub pre-releases. A shared concurrency group prevents two specialists from training at the same time.

The old notebook files are not deleted so that earlier experiments and their provenance remain inspectable.
