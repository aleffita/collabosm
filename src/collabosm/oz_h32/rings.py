"""Single-controller, multi-stream expert resident cache for the native bridge."""

import hashlib
from collections import OrderedDict
from copy import copy

import torch

from .device import Expert
from .router import stable_routes
from .schedule import Extent, Prefetch


class ExpertRings:
    def __init__(self, device, pack, layout, loader, solver, engines=2, slots=8):
        self.pack = pack
        self.layout = layout
        self.loader = loader
        self.solver = solver
        self.plan = Prefetch(engines, slots)
        self.devices = []
        self.entries = OrderedDict()
        self.epoch = 1
        self.tick = 0
        self.hits = self.misses = self.evicted = 0
        for _ in range(engines):
            d = copy(device)
            d.owner = torch.cuda.Stream()
            d.stream = type(device.stream)(d.owner.cuda_stream)
            self.devices.append(d)

    def key(self, layer, expert):
        return Extent(self.pack, self.layout, layer, expert, self.epoch)

    def retire(self, key):
        lease = self.plan.resident(key)
        resident, done, _ = self.entries[key]
        done.synchronize()
        if self.plan.demand(key) is None:
            self.plan.completed(lease)
        self.plan.last_reader_done(lease)
        del self.entries[key]
        self.evicted += 1

    def stage(self, key):
        if key != self.key(key.layer, key.expert):
            raise ValueError("wrong generation")
        if key in self.entries:
            return
        if len(self.entries) == len(self.devices) * self.plan.slots:
            self.retire(next(iter(self.entries)))
        # One cold operation consumes two estimated ticks. Actual completion
        # is always checked against CUDA, never inferred from those ticks.
        self.tick += 1
        lease = self.plan.offer(key, self.tick, 0, 2)
        if lease is None:
            raise RuntimeError("ring capacity")
        d = self.devices[self.plan.lane(lease)]
        raw, gu, down = self.loader(key.layer, key.expert)
        with torch.cuda.stream(d.owner):
            resident = Expert(d, raw, gu, down, pack=self.solver)
            done = d.owner.record_event()
        self.entries[key] = resident, done, hashlib.sha256(raw).hexdigest()

    def prefetch_certified(self, layer, weights, bias, low, high, k, errors=None):
        ids = stable_routes(weights, bias, low, high, k, errors)
        if ids is None or len(ids) > len(self.devices) * self.plan.slots:
            return False
        self.prefetch_observed(layer, ids)
        return True

    def prefetch_observed(self, layer, ids):
        """Hints only. Demand must still match the actual target's full key."""
        keys = list(dict.fromkeys(self.key(layer, v) for v in ids))
        if len(keys) > len(self.devices) * self.plan.slots:
            raise ValueError("hints exceeded resident budget")
        for key in keys:
            if key in self.entries:
                self.entries.move_to_end(key)
        for key in keys:
            self.stage(key)

    def run(self, key, q, shift):
        if key in self.entries:
            self.hits += 1
        else:
            self.misses += 1
            self.stage(key)
        resident, done, digest = self.entries[key]
        lease = self.plan.resident(key)
        d = self.devices[self.plan.lane(lease)]
        with torch.cuda.stream(d.owner):
            if not self.plan.demand(key):
                done.synchronize()
                self.plan.completed(lease)
            if self.plan.demand(key) != lease:
                raise RuntimeError("unconfirmed transfer")
            numerator, units, denominator = resident(q, shift)
            result = numerator.cpu().tolist()[0]
            unit = int(units.item())
            self.entries[key] = resident, d.owner.record_event(), digest
            self.entries.move_to_end(key)
        return result, unit, denominator, digest, self.plan.lane(lease)

    def close(self):
        for key in list(self.entries):
            self.retire(key)
