"""Dataset class for text data."""

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """Simple text dataset for causal language modeling."""
    
    def __init__(
        self, 
        filepath: str, 
        tokenizer, 
        block_size: int = 1024,
        token_offset: int = 0,      # Skip first N tokens (applied AFTER split)
        max_tokens: int = None,     # Limit total tokens (applied AFTER split)
        split: str = 'train',       # 'train' or 'val'
        val_fraction: float = 0.0   # Fraction of data to use for validation
    ):
        """
        Args:
            filepath: Path to text file
            tokenizer: HuggingFace tokenizer
            block_size: Sequence length for training
            token_offset: Number of tokens to skip from start
            max_tokens: Maximum tokens to use (None = use all)
            split: 'train' or 'val'
            val_fraction: Fraction of data to reserve for validation
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        
        self.tokenizer = tokenizer
        self.block_size = block_size
        
        # Tokenize full text
        all_tokens = self.tokenizer.encode(text)
        total_len = len(all_tokens)
        
        # Calculate split indices
        val_len = int(total_len * val_fraction)
        train_len = total_len - val_len
        
        if split == 'train':
            self.tokens = all_tokens[:train_len]
            print(f"Split 'train': {len(self.tokens):,} tokens (of {total_len:,})")
        elif split == 'val':
            self.tokens = all_tokens[train_len:]
            print(f"Split 'val': {len(self.tokens):,} tokens (of {total_len:,})")
        else:
            raise ValueError(f"Invalid split: {split}")
        
        # Apply offset (skip already-trained tokens)
        if token_offset > 0:
            if token_offset >= len(self.tokens):
                print(f"WARNING: token_offset {token_offset:,} >= split size {len(self.tokens):,}")
                self.tokens = []
            else:
                self.tokens = self.tokens[token_offset:]
                print(f"Skipping first {token_offset:,} tokens")
        
        # Apply max limit if specified
        if max_tokens is not None:
            self.tokens = self.tokens[:max_tokens]
        
        print(f"Dataset loaded: {len(self.tokens):,} tokens, {len(self):,} samples")
        if len(self.tokens) > 0:
            print(f"Token range: [{token_offset:,} : {token_offset + len(self.tokens):,}]")

    def __len__(self):
        # Use non-overlapping chunks
        # We need block_size + 1 tokens for each sample (input + target)
        if len(self.tokens) < self.block_size + 1:
            return 0
        return (len(self.tokens) - 1) // self.block_size

    def __getitem__(self, idx):
        # Non-overlapping chunks
        start_idx = idx * self.block_size
        end_idx = start_idx + self.block_size + 1
        
        chunk = self.tokens[start_idx:end_idx]
        
        input_ids = chunk[:-1]
        target_ids = chunk[1:]
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'labels': torch.tensor(target_ids, dtype=torch.long)
        }


def calculate_tokens_trained(steps: int, batch_size: int, block_size: int) -> int:
    """Calculate total tokens trained given steps, batch size, and block size."""
    return steps * batch_size * block_size