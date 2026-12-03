"""Bounded frozen-development opponent pool; no historical evaluation opponent."""

import copy
import hashlib
from pathlib import Path

import numpy as np
import torch

from octane.development import inference, make_actor
from octane.policy import SavedPolicy


def anchor_manifest(selections, source=None, extra_sources=()):
    import json

    records = []
    for selection in selections:
        value = json.loads(Path(selection).read_text())
        checkpoint = Path(value["checkpoint"]).resolve()
        digest = hashlib.sha256((checkpoint / "PPO_POLICY.pt").read_bytes()).hexdigest()
        if digest != value["sha256"]:
            raise ValueError("League anchor checksum mismatch")
        policy = SavedPolicy(checkpoint)
        if policy.observation_version != "relative_v1":
            raise ValueError("League requires development policies")
        records.append(
            {
                "selection": str(Path(selection).resolve()),
                "checkpoint": str(checkpoint),
                "sha256": digest,
            }
        )
    for anchor_source in ([source] if source is not None else []) + list(extra_sources):
        checkpoint = Path(anchor_source).resolve()
        digest = hashlib.sha256((checkpoint / "PPO_POLICY.pt").read_bytes()).hexdigest()
        if not any(r["sha256"] == digest for r in records):
            if SavedPolicy(checkpoint).observation_version != "relative_v1":
                raise ValueError("League requires development policies")
            records.append({"selection": None, "checkpoint": str(checkpoint), "sha256": digest})
    return records


class SnapshotLeague:
    def __init__(self, device, rolling_limit=3):
        self.device, self.rolling_limit = device, rolling_limit
        self.records = {}
        self.next_id = 0

    def add(self, weights, label, *, anchor=False):
        actor = make_actor(self.device)
        actor.load_state_dict(weights)
        actor.eval()
        index = self.next_id
        self.next_id += 1
        self.records[index] = {"actor": actor, "label": label, "anchor": anchor}
        return index

    def load_anchors(self, manifest):
        for record in manifest:
            self.add(
                torch.load(
                    Path(record["checkpoint"]) / "PPO_POLICY.pt",
                    map_location="cpu",
                    weights_only=True,
                ),
                record,
                anchor=True,
            )

    def eligible(self):
        fixed = [k for k, r in self.records.items() if r["anchor"]]
        rolling = [k for k, r in self.records.items() if not r["anchor"]][-self.rolling_limit :]
        return fixed + rolling

    def sample(self, rng, count):
        return rng.choice(self.eligible(), size=count)

    def actions(self, observations, ids):
        result = np.empty(len(ids), dtype=np.int64)
        for index in np.unique(ids):
            mask = ids == index
            result[mask] = inference(
                self.records[int(index)]["actor"], observations[mask], self.device
            )
        return result

    def prune(self, active_ids=()):
        keep = set(self.eligible()) | set(map(int, active_ids))
        self.records = {k: r for k, r in self.records.items() if k in keep}

    def eval(self):
        for record in self.records.values():
            record["actor"].eval()
        return self

    def state_dict(self):
        return {
            "version": 1,
            "rolling_limit": self.rolling_limit,
            "next_id": self.next_id,
            "records": {
                k: {"weights": r["actor"].state_dict(), "label": r["label"], "anchor": r["anchor"]}
                for k, r in self.records.items()
            },
        }

    def load_state_dict(self, state):
        if state["version"] != 1:
            raise ValueError("Unsupported league checkpoint")
        self.records = {}
        self.rolling_limit = state["rolling_limit"]
        for index, record in state["records"].items():
            actor = make_actor(self.device)
            actor.load_state_dict(record["weights"])
            actor.eval()
            self.records[int(index)] = {
                "actor": actor,
                "label": copy.deepcopy(record["label"]),
                "anchor": record["anchor"],
            }
        self.next_id = state["next_id"]
