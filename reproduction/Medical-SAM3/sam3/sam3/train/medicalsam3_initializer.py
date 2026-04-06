from __future__ import annotations

from typing import Iterable, Optional

from sam3.train.utils.checkpoint_utils import (
    load_checkpoint_and_apply_kernels,
    load_state_dict_into_model,
)


class MedicalSAM3CheckpointInitializer:
    """Load a Medical-SAM3 training checkpoint into a SAM3 model."""

    def __init__(
        self,
        checkpoint_path: str,
        strict: bool = True,
        ignore_missing_keys: Optional[Iterable[str]] = None,
        ignore_unexpected_keys: Optional[Iterable[str]] = None,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.strict = strict
        self.ignore_missing_keys = list(ignore_missing_keys or [])
        self.ignore_unexpected_keys = list(ignore_unexpected_keys or [])

    def __call__(self, model):
        state_dict = load_checkpoint_and_apply_kernels(
            checkpoint_path=self.checkpoint_path,
            ckpt_state_dict_keys=("model",),
            map_location="cpu",
        )
        load_state_dict_into_model(
            state_dict=state_dict,
            model=model,
            strict=self.strict,
            ignore_missing_keys=self.ignore_missing_keys,
            ignore_unexpected_keys=self.ignore_unexpected_keys,
        )
        return model
