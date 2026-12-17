# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools
import itertools
import json
import multiprocessing
import os
import tempfile
import threading
import unittest
from pathlib import Path

from parameterized import parameterized
from torchdata.nodes import IterableWrapper, ParallelMapper


_worker_state = threading.local()
_methods = [("thread", None), ("process", "spawn")]
if "forkserver" in multiprocessing.get_all_start_methods():
    _methods.append(("process", "forkserver"))


def initialize_worker(directory, worker_id):
    _worker_state.worker_id = worker_id
    with (Path(directory) / str(worker_id)).open("a") as stream:
        stream.write(json.dumps([os.getpid(), threading.get_ident()]) + "\n")


def initialized_map(value):
    return value * 2, _worker_state.worker_id, os.getpid(), threading.get_ident()


def failing_initializer(worker_id):
    if worker_id == 1:
        raise ValueError("worker initialization failed")


def double(value):
    return value * 2


class TestMapWorkerInit(unittest.TestCase):
    def assert_workers_stopped(self, existing_children):
        # Process shutdown uses a bounded join; interpreter teardown may still
        # be finishing when it returns, particularly under load.
        for child in multiprocessing.active_children():
            if child.pid not in existing_children:
                child.join(timeout=10)
                self.assertFalse(child.is_alive())

    @parameterized.expand(
        (method, context, in_order, prebatch)
        for (method, context), in_order, prebatch in itertools.product(_methods, [True, False], [None, 3])
    )
    def test_initialization_and_reset(self, method, context, in_order, prebatch):
        with tempfile.TemporaryDirectory() as directory:
            node = ParallelMapper(
                IterableWrapper(range(11)),
                initialized_map,
                num_workers=2,
                method=method,
                multiprocessing_context=context,
                in_order=in_order,
                prebatch=prebatch,
                worker_init_fn=functools.partial(initialize_worker, directory),
            )
            try:
                for epoch in range(2):
                    node.reset()
                    rows = list(node)
                    values = [row[0] for row in rows]
                    self.assertEqual(values if in_order else sorted(values), list(range(0, 22, 2)))
                    contexts = {}
                    for worker_id in range(2):
                        records = (Path(directory) / str(worker_id)).read_text().splitlines()
                        self.assertEqual(len(records), epoch + 1)
                        contexts[worker_id] = json.loads(records[-1])
                    for _, worker_id, pid, thread_id in rows:
                        self.assertEqual([pid, thread_id], contexts[worker_id])
                        if method == "process":
                            self.assertNotEqual(pid, os.getpid())
                        else:
                            self.assertEqual(pid, os.getpid())
                            self.assertNotEqual(thread_id, threading.get_ident())
            finally:
                node.shutdown()

    @parameterized.expand(
        (method, context, prebatch) for (method, context), prebatch in itertools.product(_methods, [None, 3])
    )
    def test_checkpoint_restore_initializes_new_workers(self, method, context, prebatch):
        with tempfile.TemporaryDirectory() as directory:
            node = ParallelMapper(
                IterableWrapper(range(11)),
                initialized_map,
                num_workers=2,
                method=method,
                multiprocessing_context=context,
                prebatch=prebatch,
                snapshot_frequency=3,
                worker_init_fn=functools.partial(initialize_worker, directory),
            )
            try:
                self.assertEqual(next(node)[0], 0)
                self.assertEqual(next(node)[0], 2)
                state = node.state_dict()
                expected = [row[0] for row in node]
                node.reset(state)
                self.assertEqual([row[0] for row in node], expected)
                for worker_id in range(2):
                    self.assertEqual(len((Path(directory) / str(worker_id)).read_text().splitlines()), 2)
            finally:
                node.shutdown()

    @parameterized.expand(
        (method, context, in_order, size)
        for (method, context), in_order, size in itertools.product(_methods, [True, False], [0, 1, 10])
    )
    def test_initializer_failure_reaches_caller(self, method, context, in_order, size):
        node = ParallelMapper(
            IterableWrapper(range(size)),
            double,
            num_workers=2,
            method=method,
            multiprocessing_context=context,
            in_order=in_order,
            worker_init_fn=failing_initializer,
        )
        existing_children = {child.pid for child in multiprocessing.active_children()}
        try:
            with self.assertRaisesRegex(ValueError, "(?s)worker_init_fn for worker 1.*worker initialization failed"):
                next(node)
        finally:
            node.shutdown()
        self.assert_workers_stopped(existing_children)

    def test_no_workers_does_not_call_initializer(self):
        def unexpected_initializer(worker_id):
            raise AssertionError("No worker should be initialized")

        node = ParallelMapper(IterableWrapper(range(3)), double, num_workers=0, worker_init_fn=unexpected_initializer)
        self.assertEqual(list(node), [0, 2, 4])

    def test_invalid_initializer(self):
        with self.assertRaisesRegex(TypeError, "worker_init_fn must be callable"):
            ParallelMapper(IterableWrapper(range(3)), double, num_workers=2, worker_init_fn=42)

    def test_unpicklable_initializer_cleans_up(self):
        node = ParallelMapper(
            IterableWrapper(range(3)),
            double,
            num_workers=2,
            method="process",
            multiprocessing_context="spawn",
            worker_init_fn=lambda worker_id: None,
        )
        existing_children = {child.pid for child in multiprocessing.active_children()}
        try:
            with self.assertRaisesRegex(AttributeError, "[Pp]ickle|local object"):
                next(node)
        finally:
            node.shutdown()
        self.assert_workers_stopped(existing_children)


if __name__ == "__main__":
    unittest.main()
