"""Normalize development and confirmation physical replay caches."""

from __future__ import annotations

import numpy as np


def contact_labels(contacts):
    contacts = np.asarray(contacts, dtype=np.int32)
    first = np.full(len(contacts), -1, dtype=np.int32)
    release = np.full(len(contacts), -1, dtype=np.int32)
    recontact = np.full(len(contacts), -1, dtype=np.int32)
    for candidate in range(len(contacts)):
        hit = np.flatnonzero(contacts[candidate] > 0)
        if not len(hit):
            continue
        first[candidate] = int(hit[0] + 1)
        after = np.flatnonzero(contacts[candidate, hit[0] + 1 :] == 0)
        if len(after):
            baseline = int(hit[0] + after[0] + 2)
            release[candidate] = baseline
            again = np.flatnonzero(contacts[candidate, baseline:] > 0)
            if len(again):
                recontact[candidate] = int(baseline + again[0] + 1)
    return first, release, recontact


def load_physical_cache(path):
    payload = np.load(path, allow_pickle=False)
    if "macro_frames" in payload:
        return {key: payload[key] for key in payload.files}
    required = {
        "frames",
        "step_states",
        "contacts",
        "endpoint_success",
        "candidates_normalized",
    }
    missing = required - set(payload.files)
    if missing:
        raise AssertionError(f"physical cache missing {sorted(missing)}")
    contacts = np.asarray(payload["contacts"], dtype=np.int32)
    first, release, recontact = contact_labels(contacts)
    result = {key: payload[key] for key in payload.files}
    result.update(
        {
            "scenario_id": np.asarray(payload["scene_id"]).reshape(1),
            "physical_actions": np.asarray(
                payload["actions_physical"], dtype=np.float32
            ),
            "macro_frames": np.asarray(payload["frames"], dtype=np.uint8),
            "macro_states": np.asarray(payload["states"], dtype=np.float64),
            "final_states": np.asarray(
                payload["step_states"][:, -1], dtype=np.float64
            ),
            "normalized_actions": np.asarray(
                payload["candidates_normalized"], dtype=np.float32
            ),
            "contact_blocks": contacts.reshape(len(contacts), 5, 5).sum(
                axis=2
            ),
            "first_contact_step": first,
            "contact_release_step": release,
            "recontact_step": recontact,
            "replay_max_state_error": np.asarray([0.0]),
        }
    )
    return result
