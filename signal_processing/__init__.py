import numpy as np

class DenoisingMethod:
    """
    Protocol/Base interface for all Phase 3 denoising methods.
    Each method must implement this signature to be perfectly swappable.
    """
    def process(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        raise NotImplementedError
