"""Stateful Random Sampler for resumable training."""

import torch
from torch.utils.data import Sampler
from typing import Iterator, Optional
import numpy as np


class StatefulRandomSampler(Sampler):
    """
    Random sampler that maintains state for checkpoint resumption.

    This sampler:
    - Generates a shuffled permutation of indices at initialization
    - Tracks the current position in the permutation
    - Can save/restore its state to/from checkpoints
    - Ensures reproducible training across stop/resume cycles
    """

    def __init__(
        self,
        data_source,
        generator: Optional[torch.Generator] = None,
        seed: int = 42
    ):
        """
        Args:
            data_source: Dataset to sample from
            generator: Optional torch.Generator for reproducibility
            seed: Random seed for shuffling
        """
        self.data_source = data_source
        self.seed = seed

        # Create generator if not provided
        if generator is None:
            self.generator = torch.Generator()
            self.generator.manual_seed(seed)
        else:
            self.generator = generator

        # Track position in permutation
        self.position = 0
        self.epoch = 0

        # Generate shuffled indices
        self.num_samples = len(self.data_source)
        self._generate_permutation()

    def _generate_permutation(self):
        """Generate a new random permutation of indices."""
        # Use numpy for consistent behavior across platforms
        rng = np.random.RandomState(self.seed + self.epoch)
        self.indices = rng.permutation(self.num_samples).tolist()

    def __iter__(self) -> Iterator[int]:
        """Iterate over indices starting from current position."""
        # Yield indices from current position to end
        for i in range(self.position, self.num_samples):
            yield self.indices[i]

        # After completing an epoch, reset for next epoch
        self.epoch += 1
        self.position = 0
        self._generate_permutation()

    def __len__(self):
        """Return remaining samples in current epoch."""
        return self.num_samples - self.position

    def set_position(self, position: int):
        """Set the current position in the permutation."""
        if position < 0 or position > self.num_samples:
            raise ValueError(f"Position {position} out of range [0, {self.num_samples}]")
        self.position = position

    def set_epoch(self, epoch: int):
        """Set the current epoch and regenerate permutation."""
        self.epoch = epoch
        self.position = 0
        self._generate_permutation()

    def state_dict(self):
        """Return sampler state for checkpointing."""
        return {
            'seed': self.seed,
            'epoch': self.epoch,
            'position': self.position,
            'num_samples': self.num_samples,
            'indices': self.indices,  # Save current permutation
        }

    def load_state_dict(self, state_dict):
        """Restore sampler state from checkpoint."""
        # Validate compatibility: dataset size must match
        saved_num_samples = state_dict['num_samples']
        current_num_samples = len(self.data_source)

        if saved_num_samples != current_num_samples:
            print(f"\n⚠️  WARNING: Dataset size mismatch!")
            print(f"   Checkpoint sampler size: {saved_num_samples:,}")
            print(f"   Current dataset size:    {current_num_samples:,}")
            print(f"   → Skipping sampler state restoration.")
            print(f"   → Training will start with fresh shuffle from beginning.\n")
            # Reset to initial state for current dataset
            self.position = 0
            self.epoch = 0
            self._generate_permutation()
            return

        # Restore state
        self.seed = state_dict['seed']
        self.epoch = state_dict['epoch']
        self.position = state_dict['position']
        self.num_samples = state_dict['num_samples']
        self.indices = state_dict['indices']

        print(f"✅ Restored sampler state: epoch={self.epoch}, position={self.position}/{self.num_samples}")
        print(f"   Resuming from sample index: {self.indices[self.position] if self.position < self.num_samples else 'N/A'}")

    def advance(self, steps: int):
        """
        Advance the sampler by a given number of steps (batches).
        Useful for manual synchronization.

        Args:
            steps: Number of batches to advance
        """
        self.position = min(self.position + steps, self.num_samples)
