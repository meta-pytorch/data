# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from typing import Any, Callable, Dict, Iterable, Iterator, Mapping, Optional, TypeVar

from torch import Generator, Tensor
from torch.utils.data import RandomSampler, Sampler

from torchdata.nodes.base_node import BaseNode, T

from .map import ParallelMapper

from .types import Stateful

K = TypeVar("K", covariant=True)


class IterableWrapper(BaseNode[T]):
    """Thin Wrapper that converts any Iterable (including
    torch.utils.data.IterableDataset) in to a BaseNode.

    If iterable implements the Stateful Protocol, it will be saved and restored with its
    state_dict/load_state_dict methods.

    Args:
        iterable (Iterable[T]): Iterable to convert to BaseNode. IterableWrapper calls iter() on it.

    :warning: Note the distinction between state_dict/load_state_dict defined on Iterable, vs Iterator.
        Only the Iterable's state_dict/load_state_dict are used.
    """

    NUM_YIELDED_KEY = "_num_yielded"
    ITERABLE_KEY = "iterable"

    def __init__(self, iterable: Iterable[T]):
        super().__init__()
        self.iterable = iterable
        self._it: Optional[Iterator[T]] = None

    def reset(self, initial_state: Optional[Dict[str, Any]] = None):
        self._num_yielded = 0
        self._it = None
        super().reset(initial_state)
        if initial_state is not None:
            self._num_yielded = initial_state[self.NUM_YIELDED_KEY]
            if isinstance(self.iterable, Stateful):
                self.iterable.load_state_dict(initial_state[self.ITERABLE_KEY])
                self._it = iter(self.iterable)
            else:
                self._it = iter(self.iterable)
                # Naively fast-forwarding
                for i in range(self._num_yielded):
                    try:
                        next(self._it)
                    except StopIteration:
                        raise ValueError(
                            f"Tried to fast-forward {self._num_yielded} items during init but "
                            f"hit StopIteration after {i} items, this is likely a bug or malformed state_dict"
                        )
        else:
            self._it = iter(self.iterable)

    def next(self) -> T:
        item = next(self._it)  # type: ignore [arg-type, union-attr]
        self._num_yielded += 1
        return item

    def get_state(self) -> Dict[str, Any]:
        state_dict: Dict[str, Any] = {self.NUM_YIELDED_KEY: self._num_yielded}
        if isinstance(self.iterable, Stateful):
            state_dict[self.ITERABLE_KEY] = self.iterable.state_dict()
        return state_dict


def MapStyleWrapper(map_dataset: Mapping[K, T], sampler: Sampler[K], **parallel_mapper_kwargs) -> BaseNode[T]:
    """Thin Wrapper that converts any MapDataset in to a torchdata.node.

    Args:
        map_dataset (Mapping[K, T]): Apply map_dataset.__getitem__ to the outputs of sampler.
        sampler (Sampler[K]): Sampler to generate indices for map_dataset.
        **parallel_mapper_kwargs: Optional kwargs forwarded to :class:`ParallelMapper`.
            Supported kwargs include ``num_workers`` (default 0), ``in_order``,
            ``method``, ``multiprocessing_context``, ``max_concurrent``,
            ``snapshot_frequency``, and ``prebatch``.
    """
    parallel_mapper_kwargs.setdefault("num_workers", 0)
    sampler_node: SamplerWrapper[K] = SamplerWrapper(sampler)
    mapper_node = ParallelMapper(sampler_node, map_dataset.__getitem__, **parallel_mapper_kwargs)
    return mapper_node


class SamplerWrapper(BaseNode[T]):
    """
    Convert a sampler into a BaseNode. This is nearly identical to
    IterableWrapper except it includes a hook to call set_epoch on the sampler,
    if it supports it.

    For a non-stateful RandomSampler, use a dedicated explicit torch.Generator
    for reproducible checkpoints. Restoring rewinds that generator and replays
    the sampled prefix. Other consumers of the same generator can affect replay.
    Checkpoints without generator state retain the previous skip-only behavior.

    Args:
        sampler (Sampler): Sampler to wrap.
        initial_epoch (int): initial epoch to set on the sampler
        epoch_updater (Optional[Callable[[int], int]] = None): callback to update epoch at start of new iteration. It's called at the beginning of each iterator request, except the first one.
    """

    NUM_YIELDED_KEY = "_num_yielded"
    EPOCH_KEY = "_epoch"
    SAMPLER_KEY = "_sampler"
    GENERATOR_KEY = "_sampler_initial_generator_state"
    GENERATOR_EXHAUSTED_KEY = "_sampler_generator_exhausted"

    def __init__(
        self,
        sampler: Sampler[T],
        initial_epoch: int = 0,
        epoch_updater: Optional[Callable[[int], int]] = None,
    ):
        super().__init__()
        self.sampler = sampler
        self.epoch = initial_epoch
        self._num_yielded = 0
        self._started = False
        self.epoch_updater = epoch_updater or self._default_epoch_updater
        self._it: Optional[Iterator[T]] = None
        self._generator_state: Optional[Tensor] = None
        self._generator_exhausted = False

    def _get_generator(self) -> Optional[Generator]:
        # Stateful samplers own their own checkpoint semantics. The generic
        # fast-forward path can replay a RandomSampler with an explicit generator.
        if isinstance(self.sampler, RandomSampler) and not isinstance(self.sampler, Stateful):
            return self.sampler.generator
        return None

    def reset(self, initial_state: Optional[Dict[str, Any]] = None):
        super().reset(initial_state)
        generator = self._get_generator()
        self._generator_state = None
        self._generator_exhausted = False
        if initial_state is not None:
            self._num_yielded = initial_state[self.NUM_YIELDED_KEY]
            self.epoch = initial_state[self.EPOCH_KEY]
            if hasattr(self.sampler, "set_epoch"):
                # Always first set epoch, even if sampler is Stateful. Some Stateful
                # samplers may have some specific handling to overwrite this.
                self.sampler.set_epoch(self.epoch)
            if isinstance(self.sampler, Stateful):
                self.sampler.load_state_dict(initial_state[self.SAMPLER_KEY])
                self._it = iter(self.sampler)  # type: ignore [assignment]
            else:
                if generator is not None:
                    if self.GENERATOR_KEY in initial_state:
                        generator.set_state(initial_state[self.GENERATOR_KEY])
                    # Older checkpoints lack this key; preserve existing fallback.
                    self._generator_state = generator.get_state()
                self._it = iter(self.sampler)
                for i in range(self._num_yielded):
                    try:
                        next(self._it)  # type: ignore [arg-type]
                    except StopIteration:
                        raise ValueError(
                            f"Tried to fast-forward {self._num_yielded} items during init but "
                            f"hit StopIteration after {i} items, this is likely a bug or malformed state_dict"
                        )
                if generator is not None and initial_state.get(self.GENERATOR_EXHAUSTED_KEY, False):
                    # RandomSampler can consume a final randperm while raising
                    # StopIteration. Replay that call for exhausted checkpoints.
                    try:
                        next(self._it)  # type: ignore [arg-type]
                    except StopIteration:
                        self._generator_exhausted = True
                    else:
                        raise ValueError("Exhausted sampler checkpoint still yields an item")
        else:
            self._num_yielded = 0
            if self._started:
                # Don't update epoch unless iterator has started
                self.epoch = self.epoch_updater(self.epoch)
            if hasattr(self.sampler, "set_epoch"):
                self.sampler.set_epoch(self.epoch)
            self._it = iter(self.sampler)
        self._started = self._generator_exhausted or (
            generator is not None and initial_state is not None and self._num_yielded > 0
        )

    def next(self) -> T:
        if self._num_yielded == 0:
            generator = self._get_generator()
            if generator is not None:
                # RandomSampler creates its permutation lazily on first next().
                self._generator_state = generator.get_state()
        self._started = True
        try:
            item = next(self._it)  # type: ignore [arg-type, union-attr]
        except StopIteration:
            if self._get_generator() is not None:
                self._generator_exhausted = True
            raise
        self._num_yielded += 1
        return item

    def get_state(self) -> Dict[str, Any]:
        state_dict: Dict[str, Any] = {
            self.NUM_YIELDED_KEY: self._num_yielded,
            self.EPOCH_KEY: self.epoch,
        }
        if isinstance(self.sampler, Stateful):
            state_dict[self.SAMPLER_KEY] = self.sampler.state_dict()
        else:
            generator = self._get_generator()
            if generator is not None:
                state_dict[self.GENERATOR_KEY] = (
                    generator.get_state()
                    if self._generator_state is None or not self._started
                    else self._generator_state.clone()
                )
                state_dict[self.GENERATOR_EXHAUSTED_KEY] = self._generator_exhausted
        return state_dict

    @classmethod
    def _default_epoch_updater(cls, epoch: int) -> int:
        return epoch + 1
