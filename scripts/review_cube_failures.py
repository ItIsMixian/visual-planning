"""Descriptive review of saved Cube failures; no new model/simulator run.

Native video layout: actual rollout upper-left, reference rollout lower-left,
goal in right column. Crops are visual evidence, not physical state estimates.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ffmpeg', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    read = lambda name: json.loads((args.run / name).read_text(encoding='utf-8'))
    scenes = read('scenes.json')
    actions = np.asarray(read('actions.json'))
    initial = {s['scene']: s for s in read('initial_goal_audit.json')}
    assert actions.shape == (50, len(scenes), 5) and np.isfinite(actions).all()
    failed = [s for s in scenes if not s['success']]
    stats = []
    for scene in failed:
        i = scene['scene']
        dest = args.output / f'scene_{i}'
        dest.mkdir()
        subprocess.run([str(args.ffmpeg), '-v', 'error', '-i',
                        str(args.run / scene['video']), str(dest / '%03d.png')], check=True)
        frames = sorted(dest.glob('*.png'))
        assert len(frames) == 50
        canvas = Image.new('RGB', (1568, 252), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, t in enumerate([0, 9, 24, 25, 39, 49]):
            with Image.open(frames[t]) as im:
                assert im.size == (448, 448)
                canvas.paste(im.crop((0, 0, 224, 224)), (j * 224, 28))
            draw.text((j * 224 + 5, 7), f'scene {i} frame {t}', fill='black')
        with Image.open(frames[0]) as im:
            canvas.paste(im.crop((224, 0, 448, 224)), (1344, 28))
        draw.text((1349, 7), 'GOAL', fill='black')
        canvas.save(args.output / f'scene_{i}_strip.jpg')
        a = actions[:, i]
        stats.append(dict(scene=i, initial_distance_m=initial[i]['initial_goal_distance_m'],
                          max_abs_action=float(abs(a).max()),
                          mean_action_norm=float(np.linalg.norm(a, axis=1).mean()),
                          near_bound_components=int((abs(a) > .95).sum())))
    for group in range((len(failed) + 2) // 3):
        ids = [s['scene'] for s in failed[group * 3:group * 3 + 3]]
        canvas = Image.new('RGB', (1568, 252 * len(ids)), 'white')
        for j, i in enumerate(ids):
            with Image.open(args.output / f'scene_{i}_strip.jpg') as im:
                canvas.paste(im, (0, j * 252))
        canvas.save(args.output / f'review_{group}.jpg')
    provenance = dict(source_run=args.run.name, scope='post-hoc descriptive review; no new simulation',
                      input_sha256={n: hashlib.sha256((args.run / n).read_bytes()).hexdigest()
                                    for n in ['scenes.json', 'actions.json', 'initial_goal_audit.json']},
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      decoder_sha256=hashlib.sha256(args.ffmpeg.read_bytes()).hexdigest())
    for name, data in [('action_summary.json', stats), ('provenance.json', provenance)]:
        (args.output / name).write_text(json.dumps(data, indent=2), encoding='utf-8')
    print(json.dumps({'failed_scenes': [s['scene'] for s in failed], 'output': str(args.output)}))


if __name__ == '__main__':
    main()
