# SPDX-License-Identifier: MIT
"""Adapter for dense causal attention in Hugging Face Transformers 5.27.1."""

from transformers.cache_utils import Cache, CacheLayerMixin

from .codec import PackedLayer


class Layer(CacheLayerMixin):
    is_sliding = False
    supports_early_init = False

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.store = PackedLayer(*args, **kwargs)

    def lazy_initialization(self, key_states, value_states):
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        return self.store.update(key_states, value_states)

    def get_mask_sizes(self, query_length):
        return self.store.length + query_length, 0

    def get_seq_length(self):
        return self.store.length

    def get_max_length(self):
        return -1

    def reset(self):
        self.is_initialized = False
        self.store.reset()

    def reorder_cache(self, *args, **kwargs):
        raise NotImplementedError("Beam reordering is unsupported")


def make_cache(config, **kwargs):
    """Build an explicit per-layer cache. Pass it as cache."""
    if (
        not config.num_hidden_layers
        or getattr(config, "sliding_window", None)
        or any(
            t != "full_attention" for t in getattr(config, "layer_types", None) or ()
        )
    ):
        raise ValueError("Only full-attention decoder layers are supported")
    return Cache(layers=[Layer(i, **kwargs) for i in range(config.num_hidden_layers)])
