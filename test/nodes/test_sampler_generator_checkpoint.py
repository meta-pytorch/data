# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import io

import pytest
import torch
from torch.utils.data import RandomSampler
from torchdata.nodes.adapters import SamplerWrapper
from torchdata.nodes.loader import Loader


@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize("midpoint", [0, 1, 4, 10])
@pytest.mark.parametrize("fresh_node", [False, True])
def test_random_sampler_explicit_generator_checkpoint(replacement, midpoint, fresh_node):
    def make_node(seed):
        generator = torch.Generator().manual_seed(seed)
        data = list(range(10))
        sampler = RandomSampler(data, replacement=replacement, generator=generator)
        return SamplerWrapper(sampler)

    node = make_node(12)
    prefix = [next(node) for _ in range(midpoint)]
    state = copy.deepcopy(node.state_dict())
    expected_tail = list(node)
    assert len(prefix) + len(expected_tail) == 10
    node.reset()
    expected_next_epoch = list(node)

    target = make_node(44) if fresh_node else node
    target.reset(state)
    assert list(target) == expected_tail
    target.reset()
    assert list(target) == expected_next_epoch
    # Repeated restores must preserve input and replay exactly.
    target.reset(state)
    assert list(target) == expected_tail


def test_generator_checkpoint_before_iteration_after_external_advance():
    generator = torch.Generator().manual_seed(10)
    node = SamplerWrapper(RandomSampler(list(range(10)), generator=generator))
    initial = node.state_dict()
    node.reset(initial)
    # The caller explicitly owns this generator; before iteration starts its
    # state still determines the permutation.
    torch.rand(5, generator=generator)
    state = node.state_dict()
    expected = list(node)
    node.reset(state)
    assert list(node) == expected


@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize("count", [10, 20, 32, 33])
@pytest.mark.parametrize("drain_restored", [False, True])
def test_restore_after_exhaustion_then_reset(replacement, count, drain_restored):
    def make(seed):
        return SamplerWrapper(
            RandomSampler(
                list(range(10)),
                replacement=replacement,
                num_samples=count,
                generator=torch.Generator().manual_seed(seed),
            )
        )

    first = make(123)
    assert len(list(first)) == count
    state = copy.deepcopy(first.state_dict())
    first.reset()
    expected = list(first)
    second = make(456)
    second.reset(state)
    if drain_restored:
        assert list(second) == []
    second.reset()
    assert list(second) == expected


@pytest.mark.parametrize("midpoint", [1, 4, 10])
def test_restore_started_sampler_then_reset_without_draining(midpoint):
    def make(seed):
        return SamplerWrapper(RandomSampler(list(range(10)), generator=torch.Generator().manual_seed(seed)))

    first = make(123)
    _ = [next(first) for _ in range(midpoint)]
    state = copy.deepcopy(first.state_dict())
    first.reset()
    expected = list(first)
    second = make(456)
    second.reset(state)
    second.reset()
    assert list(second) == expected
    assert second.epoch == first.epoch


@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize("position", [0, 1, 31, 32, 33])
def test_loader_serialized_checkpoint(replacement, position):
    def make(seed):
        sampler = RandomSampler(
            range(11), replacement=replacement, num_samples=33, generator=torch.Generator().manual_seed(seed)
        )
        return Loader(SamplerWrapper(sampler))

    loader = make(1)
    iterator = iter(loader)
    for _ in range(position):
        next(iterator)
    stream = io.BytesIO()
    torch.save(loader.state_dict(), stream)
    stream.seek(0)
    state = torch.load(stream, weights_only=True)
    expected = list(iterator)
    if not expected:
        expected = list(loader)
    restored = make(2)
    restored.load_state_dict(state)
    assert list(restored) == expected
    assert list(restored) == list(loader)


def test_legacy_checkpoint_and_implicit_generator():
    node = SamplerWrapper(RandomSampler(range(5)))
    next(node)
    legacy = node.state_dict()
    assert set(legacy) == {node.EPOCH_KEY, node.NUM_YIELDED_KEY}
    target = SamplerWrapper(RandomSampler(range(5), generator=torch.Generator().manual_seed(4)))
    target.reset(legacy)
    assert len(list(target)) == 4


def test_stateful_sampler_owns_checkpoint():
    class CustomSampler(RandomSampler):
        def state_dict(self):
            return {"custom": 42}

        def load_state_dict(self, state):
            self.restored = state

    sampler = CustomSampler(range(4), generator=torch.Generator().manual_seed(1))
    node = SamplerWrapper(sampler)
    next(node)
    state = node.state_dict()
    assert set(state) == {node.NUM_YIELDED_KEY, node.EPOCH_KEY, node.SAMPLER_KEY}
    node.reset(state)
    assert sampler.restored == {"custom": 42}


def test_malformed_exhausted_checkpoint():
    node = SamplerWrapper(RandomSampler(range(5), generator=torch.Generator().manual_seed(1)))
    state = node.state_dict()
    state[node.GENERATOR_EXHAUSTED_KEY] = True
    with pytest.raises(ValueError, match="still yields"):
        node.reset(state)
