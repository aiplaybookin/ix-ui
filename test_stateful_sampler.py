"""Test script for StatefulRandomSampler."""

from stateful_sampler import StatefulRandomSampler
from torch.utils.data import Dataset, DataLoader


class DummyDataset(Dataset):
    """Simple dataset for testing."""
    def __init__(self, size=100):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return idx


def test_stateful_sampler():
    """Test that sampler state can be saved and restored."""
    print("=" * 60)
    print("Testing StatefulRandomSampler")
    print("=" * 60)

    # Create dataset and sampler
    dataset = DummyDataset(size=100)
    sampler1 = StatefulRandomSampler(dataset, seed=42)

    # Create dataloader
    loader1 = DataLoader(dataset, batch_size=10, sampler=sampler1)

    # Iterate through 3 batches
    print("\n1. First run - collecting first 3 batches:")
    batches1 = []
    for i, batch in enumerate(loader1):
        if i >= 3:
            break
        batches1.append(batch.tolist())
        print(f"   Batch {i}: {batch.tolist()[:5]}... (showing first 5)")

    print(f"\n   Sampler position after 3 batches: {sampler1.position}")

    # Save state
    state = sampler1.state_dict()
    print(f"   Saved state: epoch={state['epoch']}, position={state['position']}")

    # Create new sampler and restore state
    print("\n2. Second run - restoring state and continuing:")
    sampler2 = StatefulRandomSampler(dataset, seed=42)
    sampler2.load_state_dict(state)
    loader2 = DataLoader(dataset, batch_size=10, sampler=sampler2)

    # Collect next 2 batches
    batches2 = []
    for i, batch in enumerate(loader2):
        if i >= 2:
            break
        batches2.append(batch.tolist())
        print(f"   Batch {i}: {batch.tolist()[:5]}... (showing first 5)")

    # Verify that we can continue from the original sampler
    print("\n3. Continuing from original sampler (should match second run):")
    batches3 = []
    for i, batch in enumerate(loader1):
        if i >= 2:
            break
        batches3.append(batch.tolist())
        print(f"   Batch {i}: {batch.tolist()[:5]}... (showing first 5)")

    # Verify they match
    print("\n4. Verification:")
    if batches2 == batches3:
        print("   ✅ SUCCESS: Restored sampler produces same batches as continuing!")
    else:
        print("   ❌ FAILED: Batches don't match!")
        print(f"   Restored: {batches2}")
        print(f"   Original: {batches3}")

    # Test full shuffle reproducibility
    print("\n5. Testing full shuffle reproducibility:")
    sampler_a = StatefulRandomSampler(dataset, seed=99)
    sampler_b = StatefulRandomSampler(dataset, seed=99)

    indices_a = list(iter(sampler_a))[:20]
    indices_b = list(iter(sampler_b))[:20]

    print(f"   Sampler A (first 20): {indices_a}")
    print(f"   Sampler B (first 20): {indices_b}")

    if indices_a == indices_b:
        print("   ✅ SUCCESS: Same seed produces same shuffle!")
    else:
        print("   ❌ FAILED: Same seed produces different shuffles!")

    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    test_stateful_sampler()
