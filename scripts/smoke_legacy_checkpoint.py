"""CPU-only load/forward probe of the hash-pinned historical full-object checkpoint."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback

EXPECTED = 'fdc3ca3e336dc475ce9c2be6116893213fe53c30f345e291eec8a962b1acaa06'
SOURCE_HASHES = {
    'jepa.py': 'a666ffe62056223c5b5d9b3dd9a50d887a7b7bb54f69a799e8359faf38241983',
    'module.py': '64f8793bb66ef23edb5a49c5b969edb078a87c0f317b51c6f18db3cf9fa53f63',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compat-vit440', action='store_true', help='Apply logged instance-only ViT 4.40 configuration/dropout repairs')
    p.add_argument('--data', type=Path, help='Also verify real-data preprocessing and batched planning costs')
    p.add_argument('--closed-loop', action='store_true', help='Run the reduced CPU policy/CEM/simulator integration probe')
    p.add_argument('--closed-loop-config', type=Path, help='Explicit CPU evaluation budget overrides')
    args = p.parse_args()
    if args.closed_loop and not args.data:
        p.error('--closed-loop requires --data')
    args.output.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2), encoding='utf-8')
    save('config.json', {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()})
    save('environment.json', {d.metadata['Name']: d.version for d in importlib.metadata.distributions()})
    save('code.json', {'script_sha256': sha(Path(__file__)), 'source': json.loads((args.source / 'source.json').read_text())})
    try:
        actual = sha(args.checkpoint)
        if actual != EXPECTED:
            raise ValueError('Checkpoint hash mismatch')
        manifest = json.loads((args.source / 'source.json').read_text())
        if manifest['files'] != SOURCE_HASHES:
            raise ValueError('Unexpected source manifest')
        for filename, expected in SOURCE_HASHES.items():
            if sha(args.source / filename) != expected:
                raise ValueError('Source hash mismatch: ' + filename)
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
        os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
        sys.path.insert(0, str(args.source.resolve()))
        import torch
        torch.set_num_threads(4)
        torch.manual_seed(42)
        model = torch.load(args.checkpoint, map_location='cpu', weights_only=False).eval()
        repairs = []
        if args.compat_vit440:
            if importlib.metadata.version('transformers') != '4.40.2':
                raise ValueError('This compatibility adapter requires transformers 4.40.2')
            from transformers import ViTConfig
            from transformers.models.vit.modeling_vit import ViTSelfAttention
            config = model.encoder.config
            defaults = ViTConfig()
            for key in ('output_attentions', 'output_hidden_states', 'torchscript'):
                if not hasattr(config, key):
                    value = vars(config).get('_' + key, getattr(defaults, key))
                    setattr(config, key, value)
                    repairs.append({'field': 'encoder.config.' + key, 'value': value})
            for name, layer in model.named_modules():
                if isinstance(layer, ViTSelfAttention) and not hasattr(layer, 'dropout'):
                    rate = config.attention_probs_dropout_prob
                    if rate != 0:
                        raise ValueError('Refusing dropout repair for nonzero saved probability')
                    layer.dropout = torch.nn.Identity()
                    repairs.append({'field': name + '.dropout', 'value': 'Identity (saved probability 0, eval only)'})
        save('compatibility.json', repairs)
        action_dim = model.action_encoder.patch_embed.in_channels
        image_size = model.encoder.config.image_size
        inputs = {'pixels': torch.zeros(1, 1, 3, image_size, image_size),
                  'action': torch.zeros(1, 1, action_dim)}
        with torch.inference_mode():
            encoded = model.encode(inputs)
            predicted = model.predict(encoded['emb'], encoded['act_emb'])
            if not torch.isfinite(predicted).all():
                raise ValueError('Non-finite prediction')
        result = {'passed': True, 'checkpoint_sha256': actual,
                  'model_class': type(model).__module__ + '.' + type(model).__name__,
                  'action_dim': action_dim, 'image_size': image_size,
                  'embedding_shape': list(encoded['emb'].shape),
                  'prediction_shape': list(predicted.shape),
                  'scope': 'Synthetic zero-input CPU load/encode/predict only; no task performance or historical equivalence claim.'}
        if args.data:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
            save('real_data_code.json', {name: sha(Path(__file__).resolve().parents[1] / 'src' / 'visual_planning' / name)
                                       for name in ('baseline_probe.py', 'pusht_replay.py', 'closed_loop_probe.py')})
            if args.closed_loop:
                from visual_planning.closed_loop_probe import check_closed_loop
                overrides = json.loads(args.closed_loop_config.read_text()) if args.closed_loop_config else None
                result['closed_loop'] = check_closed_loop(model, args.data, save, overrides)
            else:
                from visual_planning.baseline_probe import check_real_data
                result['real_data'] = check_real_data(model, args.data, save)
        save('result.json', result)
        print(json.dumps(result, indent=2))
    except BaseException:
        save('failure.json', {'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
