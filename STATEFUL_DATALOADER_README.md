# Stateful DataLoader Implementation

This implementation provides a robust solution for resumable training with proper dataloader state management.

## Problem Statement

When training deep learning models, you often need to stop and resume training. However, standard PyTorch DataLoaders with `shuffle=True` have issues:

1. **No State Persistence**: DataLoader shuffle state is not saved in checkpoints
2. **Inconsistent Shuffling**: Each resume creates a new shuffle order
3. **Data Overlap/Missing**: Without tracking, you may see duplicate samples or miss some entirely

## Our Solution

We implemented a **StatefulRandomSampler** that:
- ✅ Maintains a reproducible shuffle order using a fixed seed
- ✅ Tracks the current position in the shuffle permutation
- ✅ Saves/restores state with model checkpoints
- ✅ Integrates seamlessly with PyTorch Lightning

## Architecture

### Components

1. **`stateful_sampler.py`**: StatefulRandomSampler class
   - Generates reproducible shuffled permutations
   - Tracks position within the permutation
   - Provides `state_dict()` and `load_state_dict()` for checkpointing

2. **`model.py`**: Modified SmolLM2Lightning model
   - Stores reference to the train sampler
   - Saves sampler state in `on_save_checkpoint()`
   - Restores sampler state in `on_load_checkpoint()`
   - Updates sampler position in `on_train_batch_end()`

3. **`train.py`**: Updated training script
   - Creates dataloaders with StatefulRandomSampler
   - Links sampler to model before training

## How It Works

### During Training

```
Step 1: Create sampler with seed
    └─> Generates shuffled permutation [83, 53, 70, 45, ...]

Step 2: DataLoader iterates through samples
    └─> Position tracks: 0 -> 8 -> 16 -> 24 -> ...

Step 3: Save checkpoint at step 500
    └─> Checkpoint includes: {model, optimizer, sampler_state}
    └─> sampler_state = {epoch: 0, position: 4000, indices: [...]}
```

### During Resume

```
Step 1: Load checkpoint
    └─> Restore: model weights, optimizer state, sampler state

Step 2: Sampler continues from saved position
    └─> Starts at position 4000 in the same permutation
    └─> No duplicate samples, same shuffle order

Step 3: Training continues seamlessly
    └─> As if it never stopped!
```

## Key Features

### 1. Reproducible Shuffling
```python
sampler1 = StatefulRandomSampler(dataset, seed=42)
sampler2 = StatefulRandomSampler(dataset, seed=42)
# Both produce identical shuffle orders
```

### 2. Position Tracking
```python
# Sampler automatically tracks position during training
# Updated after each batch via on_train_batch_end()
print(f"Current position: {sampler.position}/{sampler.num_samples}")
```

### 3. State Persistence
```python
# Automatically saved with model checkpoints
checkpoint = {
    'model': model.state_dict(),
    'optimizer': optimizer.state_dict(),
    'sampler_state': sampler.state_dict()  # ← Our addition
}
```

### 4. Seamless Integration
```python
# Just create dataloader with our sampler
train_loader = DataLoader(
    dataset,
    batch_size=8,
    sampler=StatefulRandomSampler(dataset, seed=42)  # Instead of shuffle=True
)
```

## Usage Example

### Basic Training

```python
from stateful_sampler import StatefulRandomSampler

# Create dataset and sampler
dataset = TextDataset(...)
sampler = StatefulRandomSampler(dataset, seed=42)

# Create dataloader
train_loader = DataLoader(dataset, batch_size=8, sampler=sampler)

# Create model and link sampler
model = SmolLM2Lightning(...)
model.set_train_sampler(sampler)

# Train (sampler state saved automatically)
trainer.fit(model, train_loader)
```

### Resuming Training

```python
# Create dataset and sampler
dataset = TextDataset(...)
sampler = StatefulRandomSampler(dataset, seed=42)

# Create dataloader
train_loader = DataLoader(dataset, batch_size=8, sampler=sampler)

# Create model and link sampler
model = SmolLM2Lightning(...)
model.set_train_sampler(sampler)

# Resume from checkpoint (sampler state restored automatically)
trainer.fit(model, train_loader, ckpt_path="checkpoint.ckpt")
```

## Benefits

### ✅ Correctness
- No duplicate samples across resume sessions
- No missing samples in the dataset
- Exact same shuffle order maintained

### ✅ Reproducibility
- Same seed = same shuffle order
- Can reproduce exact training runs
- Deterministic behavior across restarts

### ✅ Flexibility
- Stop training anytime
- Resume from any checkpoint
- Continue exactly where you left off

### ✅ Performance
- No performance overhead during training
- Efficient state serialization
- Works with multi-worker DataLoaders

## Comparison with Previous Approach

### Before (Sample Offset Method)

```
Phase 1: Train on samples [0:40000]
    └─> Save checkpoint

Phase 2: Create NEW dataset starting at sample 40000
    └─> Train on samples [40000:end]
    └─> But shuffle order is different!
```

**Issues:**
- ❌ Inconsistent shuffle order between phases
- ❌ Need to create new datasets with different offsets
- ❌ Shuffle seed changes each resume
- ❌ Dataset size mismatch when loading checkpoints

### After (Stateful Sampler) - FIXED

```
Phase 1: Train on FULL dataset with shuffle
    └─> Sampler tracks position in shuffle order
    └─> Save checkpoint (includes sampler state)

Phase 2: Use SAME full dataset
    └─> Load checkpoint
    └─> Sampler resumes from saved position in SAME shuffle
    └─> Continue training seamlessly
```

**Benefits:**
- ✅ Single dataset throughout all phases
- ✅ Consistent shuffle order maintained across all resumes
- ✅ Resume from ANY checkpoint without data issues
- ✅ Dataset size validation prevents incompatible restores
- ✅ Automatic fallback to fresh shuffle if dataset changes

## Implementation Details

### StatefulRandomSampler

```python
class StatefulRandomSampler:
    def __init__(self, data_source, seed=42):
        self.seed = seed
        self.epoch = 0
        self.position = 0
        self._generate_permutation()  # Creates shuffled indices

    def __iter__(self):
        # Yield indices from current position
        for i in range(self.position, self.num_samples):
            yield self.indices[i]
        # Reset for next epoch
        self.epoch += 1
        self.position = 0
        self._generate_permutation()

    def state_dict(self):
        return {
            'epoch': self.epoch,
            'position': self.position,
            'indices': self.indices,  # Full permutation
            'seed': self.seed
        }
```

### Model Integration

```python
class SmolLM2Lightning(pl.LightningModule):
    def on_train_batch_end(self, outputs, batch, batch_idx):
        # Update sampler position after each batch
        if self.train_sampler:
            self.train_sampler.set_position(
                self.train_sampler.position + batch_size
            )

    def on_save_checkpoint(self, checkpoint):
        # Save sampler state
        if self.train_sampler:
            checkpoint['sampler_state'] = self.train_sampler.state_dict()

    def on_load_checkpoint(self, checkpoint):
        # Restore sampler state
        if 'sampler_state' in checkpoint and self.train_sampler:
            self.train_sampler.load_state_dict(checkpoint['sampler_state'])
```

## Testing

Run the test script to verify functionality:

```bash
python test_stateful_sampler.py
```

This tests:
- State save/restore
- Shuffle reproducibility
- Position tracking
- Batch iteration consistency

## Dataset Compatibility Validation

The implementation includes automatic validation when loading sampler state:

```python
def load_state_dict(self, state_dict):
    # Check if dataset size matches
    if saved_num_samples != current_num_samples:
        print("⚠️  WARNING: Dataset size mismatch!")
        print("   → Skipping sampler state restoration")
        print("   → Training will start with fresh shuffle")
        return

    # Only restore if compatible
    self.position = state_dict['position']
    self.indices = state_dict['indices']
```

**What this prevents:**
- Loading Phase 1 checkpoint (100k samples) into Phase 2 with offset dataset (60k samples)
- Crashes from index out of bounds errors
- Silent data corruption from mismatched indices

**What happens on mismatch:**
- Warning is displayed
- Sampler state is NOT restored
- Training continues with a fresh shuffle from the beginning
- Training can still proceed (just without exact resume)

## Best Practices

1. **Always set a fixed seed** for reproducibility
2. **Link sampler to model** before training/loading checkpoints
3. **Use the same dataset** across all training phases
4. **Don't change dataset size** between checkpoint save and resume
5. **Check sampler state** in checkpoint files to verify saving

## Troubleshooting

### Issue: Different shuffle order on resume
**Solution**: Ensure you're using the same seed when creating the sampler

### Issue: Sampler state not saved
**Solution**: Verify you called `model.set_train_sampler(sampler)` before training

### Issue: Position not updating
**Solution**: Check that `on_train_batch_end()` is being called (enable Lightning's progress bar)

## Future Enhancements

Potential improvements:
- [ ] Support for distributed training (DDP)
- [ ] Multi-epoch state tracking
- [ ] Integration with HuggingFace Trainer
- [ ] Visualization of shuffle patterns
