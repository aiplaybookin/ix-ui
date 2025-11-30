"""Stateful DataLoader wrapper for PyTorch Lightning compatibility."""

from torch.utils.data import DataLoader


class StatefulDataLoader(DataLoader):
    """
    DataLoader wrapper that implements state_dict/load_state_dict.

    This makes PyTorch Lightning recognize the DataLoader as resumable,
    eliminating warnings about unreliable results when resuming mid-epoch.

    The state is delegated to the underlying StatefulRandomSampler.
    """

    def __init__(self, *args, **kwargs):
        """Initialize DataLoader and store sampler reference."""
        super().__init__(*args, **kwargs)

        # Store reference to the sampler for state management
        # The sampler is set in the parent DataLoader.__init__
        self._stateful_sampler = None
        if hasattr(self, 'sampler') and hasattr(self.sampler, 'state_dict'):
            self._stateful_sampler = self.sampler

    def state_dict(self):
        """
        Return DataLoader state for checkpointing.

        Delegates to the underlying StatefulRandomSampler.
        """
        if self._stateful_sampler is not None:
            return {
                'sampler_state': self._stateful_sampler.state_dict()
            }
        return {}

    def load_state_dict(self, state_dict):
        """
        Restore DataLoader state from checkpoint.

        Delegates to the underlying StatefulRandomSampler.
        """
        if self._stateful_sampler is not None and 'sampler_state' in state_dict:
            self._stateful_sampler.load_state_dict(state_dict['sampler_state'])
            print(f"📂 DataLoader: Restored sampler state")
        elif 'sampler_state' not in state_dict:
            print(f"⚠️  DataLoader: No sampler state in checkpoint")
