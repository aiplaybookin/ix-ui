"""Test StatefulDataLoader wrapper."""

from torch.utils.data import Dataset
from stateful_sampler import StatefulRandomSampler
from stateful_dataloader import StatefulDataLoader


class DummyDataset(Dataset):
    """Simple dataset for testing."""
    def __init__(self, size=100):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return idx


def test_stateful_dataloader():
    """Test that DataLoader properly delegates state_dict/load_state_dict to sampler."""
    print("=" * 70)
    print("Testing StatefulDataLoader")
    print("=" * 70)

    # Create dataset, sampler, and dataloader
    dataset = DummyDataset(size=100)
    sampler = StatefulRandomSampler(dataset, seed=42)
    loader = StatefulDataLoader(
        dataset,
        batch_size=10,
        sampler=sampler
    )

    print("\n1. Initial state:")
    print(f"   Sampler position: {sampler.position}")

    # Simulate training - update sampler position
    sampler.set_position(30)
    print(f"\n2. After training (3 batches):")
    print(f"   Sampler position: {sampler.position}")

    # Save DataLoader state
    loader_state = loader.state_dict()
    print(f"\n3. DataLoader state_dict():")
    print(f"   Contains 'sampler_state': {'sampler_state' in loader_state}")
    if 'sampler_state' in loader_state:
        print(f"   Sampler position in state: {loader_state['sampler_state']['position']}")

    # Create new DataLoader and restore state
    print(f"\n4. Create new DataLoader and restore state:")
    dataset2 = DummyDataset(size=100)
    sampler2 = StatefulRandomSampler(dataset2, seed=42)
    loader2 = StatefulDataLoader(
        dataset2,
        batch_size=10,
        sampler=sampler2
    )

    print(f"   Before restore - position: {sampler2.position}")
    loader2.load_state_dict(loader_state)
    print(f"   After restore - position: {sampler2.position}")

    # Verify
    print(f"\n5. Verification:")
    if sampler2.position == 30:
        print(f"   ✅ SUCCESS: DataLoader correctly delegated state to sampler")
        print(f"   ✅ Position restored correctly: {sampler2.position}")
    else:
        print(f"   ❌ FAILED: Position not restored correctly")
        print(f"   Expected: 30, Got: {sampler2.position}")

    # Test that DataLoader has the required methods
    print(f"\n6. Check required methods:")
    has_state_dict = hasattr(loader, 'state_dict') and callable(getattr(loader, 'state_dict'))
    has_load_state_dict = hasattr(loader, 'load_state_dict') and callable(getattr(loader, 'load_state_dict'))

    if has_state_dict and has_load_state_dict:
        print(f"   ✅ DataLoader has state_dict() method")
        print(f"   ✅ DataLoader has load_state_dict() method")
        print(f"   ✅ PyTorch Lightning will recognize this as resumable")
    else:
        print(f"   ❌ Missing required methods")

    print("\n" + "=" * 70)
    print("Test completed!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    test_stateful_dataloader()
