# MEI-QX

Modular Expert Intelligence — Sequential eXecution.

MEI-QX is a local-first AI orchestration project for resource-constrained devices. Its central scheduler enforces one active specialist worker at a time.

## Initial principles

- Sequential model execution to bound peak RAM.
- OS-level scheduler lock to prevent overlapping workers.
- Subprocess isolation, timeouts, and cleanup.
- Strict JSON contracts and output validation.
- Persistent task queue and checkpoints.
- llama.cpp/GGUF model support planned.

## Status

Phase 1 implementation is not yet complete. Android/Termux compatibility and real model execution must be tested before claiming support.
