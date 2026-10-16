"""Label-blind, fixed-coordinate image controls for exploratory Cube scoring.

The red-object prior is specific to this benchmark. A goal-centered region is
not an object segmentation mask, and interventions are not causal pose edits.
"""
import numpy as np


VARIANTS = ('original', 'keep_goal', 'keep_control', 'erase_goal', 'erase_control')


def regions(goal, side=64, min_pixels=4):
    if goal.shape != (224, 224, 3) or goal.dtype != np.uint8:
        raise ValueError('Expected original 224x224 uint8 RGB')
    if not 1 <= side <= 112:
        raise ValueError('Region must allow a disjoint control')
    r, g, b = goal.astype(float).transpose(2, 0, 1)
    mask = (r > 60) & (r > 1.5*g) & (r > 1.5*b)
    yy, xx = np.nonzero(mask)
    if len(xx) < min_pixels:
        return {'eligible': False, 'red_pixels': len(xx), 'reason': 'goal red object not visible'}
    cx, cy = float(np.median(xx)), float(np.median(yy))
    x = int(np.clip(round(cx-side/2), 0, 224-side))
    y = int(np.clip(round(cy-side/2), 0, 224-side))
    obj = (x, y, x+side, y+side)
    corners = [(a, b, a+side, b+side) for b in (0, 224-side) for a in (0, 224-side)]
    def overlap(a, b):
        return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    choices = [v for v in corners if overlap(v, obj) == 0 and not mask[v[1]:v[3], v[0]:v[2]].any()]
    if not choices:
        return {'eligible': False, 'red_pixels': len(xx), 'reason': 'no disjoint red-free corner'}
    control = max(choices, key=lambda v: (v[0]+side/2-cx)**2 + (v[1]+side/2-cy)**2)
    return {'eligible': True, 'red_pixels': len(xx), 'goal_box': obj, 'control_box': control,
            'goal_center': (cx, cy), 'side': side}


def transform(images, region, variant, fill=(124, 116, 104)):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if images.dtype != np.uint8 or images.shape[-3:] != (224, 224, 3):
        raise ValueError('Expected raw RGB batch')
    out = images.copy()
    if variant == 'original' or not region['eligible']:
        return out
    box = region['goal_box' if variant.endswith('goal') else 'control_box']
    x0, y0, x1, y1 = box
    if variant.startswith('keep'):
        out[...] = fill
        out[..., y0:y1, x0:x1, :] = images[..., y0:y1, x0:x1, :]
    else:
        out[..., y0:y1, x0:x1, :] = fill
    return out


def feature_costs(features):
    """First feature is the goal; remaining features are ordered candidates."""
    f = np.asarray(features, dtype=np.float64).reshape(len(features), -1)
    if not np.isfinite(f).all() or len(f) != 63:
        raise ValueError('Expected goal and 62 finite features')
    norms = np.linalg.norm(f, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError('Cosine undefined for zero feature')
    return {'l2': np.square(f[1:] - f[0]).sum(1),
            'cosine': 1-(f[1:] @ f[0])/(norms[1:]*norms[0]),
            'candidate_norm': norms[1:], 'goal_norm': norms[0]}


def outcome(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels, dtype=bool)
    if scores.shape != (62,) or labels.shape != (62,) or not np.isfinite(scores).all():
        raise ValueError('Expected 62 scores and labels')
    ties = np.flatnonzero(scores == scores.min())
    return float(labels[ties].mean())

