# MEI-QX Kaggle specialist notebooks

Import and run these notebooks in Kaggle **one at a time**:

1. [Coding Specialist](MEI-QX_Coding_Specialist_Kaggle.ipynb) — Nan-Do Python instruction dataset, role `coding`.
2. [Code Reviewer Specialist](MEI-QX_Code_Reviewer_Specialist_Kaggle.ipynb) — dedicated code-review chat dataset, role `reviewer`.

Both notebooks refresh the MEI-QX `main` checkout before installing packages and verify the Transformers `warmup_ratio` compatibility guard. Both default to CPU LoRA; Kaggle Internet must be enabled. No GPU is required for the default path.

Run the Coding notebook fully, save its output, then run the Reviewer notebook. **Do not run both simultaneously.** The adapters have separate output folders and are not merged together.

Each notebook uses one epoch, at most 1,000 curated examples, a 240-minute training slice, and periodic checkpoints. If a run reaches the time slice, rerun its training cell in the same Kaggle session to resume from the saved checkpoint. Keep the dataset manifest and training report with the resulting adapter.

These are fine-tunes of the existing `Qwen/Qwen2.5-Coder-0.5B-Instruct` base model, not training from scratch. Validate adapters on independent benchmarks before using them as production specialists. Review each dataset's license and source attribution before redistributing derived data or adapters.
