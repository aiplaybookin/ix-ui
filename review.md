# Code Review: SmolLM2-135M Training

## Overview
The project implements a training pipeline for the SmolLM2-135M model using PyTorch Lightning. It includes a custom model definition, a stateful data sampler for resumable training, and a two-phase training script.

## Strengths
- **Modular Structure**: The code is well-organized into separate files for configuration, model, dataset, and training logic.
- **Resumability**: The implementation of `StatefulRandomSampler` and `StatefulDataLoader` is a robust way to ensure training can be resumed exactly where it left off, which is critical for long training runs.
- **Architecture Verification**: Phase 0 explicitly validates the custom architecture against the official pretrained weights, ensuring the model definition is correct.
- **Documentation**: The README provides a clear explanation of the architecture and training process.

## Critical Issues

### 1. Validation Data Leakage
**Severity: High**
In `train.py`, the validation dataset is created from the same file as the training dataset:
```python
    val_dataset = TextDataset(
        DATA_CONFIG["train_file"],
        tokenizer,
        block_size=DATA_CONFIG["val_block_size"],
        token_offset=0  # Validation uses full data
    )
```
And `train_dataset` also starts from `token_offset=sample_offset` (which is 0 in Phase 1).
This means the model is validating on the exact same data it is training on (at least for the beginning of the file). This invalidates the validation metrics as they will simply reflect overfitting capability rather than generalization.
**Recommendation**: Split the `input.txt` into `train.txt` and `val.txt` beforehand, or implement a split logic in `dataset.py` that ensures non-overlapping regions for train and val.

### 2. Data Sampling Efficiency
**Severity: Medium**
The `TextDataset` creates samples with a stride of 1 token (implicit in `__getitem__` accessing `tokens[idx:idx+block_size]`).
While valid, this means that two adjacent samples share 1023 tokens.
With `max_steps=5000` and `batch_size=8`, the model sees 40,000 samples.
Since the sampler is random, the model sees random 1024-token windows.
This is computationally inefficient for "tokens seen" because the model spends most of its compute re-processing the same tokens in slightly different contexts.
**Recommendation**: Change `TextDataset` to yield non-overlapping chunks (stride = `block_size`). This ensures every compute cycle is spent on new tokens (until the dataset is exhausted).
```python
    def __len__(self):
        return len(self.tokens) // self.block_size

    def __getitem__(self, idx):
        start_idx = idx * self.block_size
        # ...
```

## Minor Observations
- **Memory Usage**: `TextDataset` loads the entire file into memory. For the current scale (41M tokens), this is fine (~160MB), but for larger datasets, this will OOM. Consider using `mmap` or streaming.
- **Hardcoded Paths**: `train.py` references `input.txt` directly in `DATA_CONFIG`. It would be better to make this a command-line argument or more easily configurable.

## Conclusion
The codebase is solid for a small-scale experiment. Fixing the validation split is the most urgent task to ensure meaningful metrics.
