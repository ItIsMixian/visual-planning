"""Pinned official Cube model loader shared by evaluation and diagnostics."""
import ast
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


WEIGHT_HASHES = {
    'cube': '2839a907362f403f9136383016e91774373a295d958ae75121791f22a9fddf89',
    'pusht': '48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607',
    'tworooms': '566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd',
}


def load_cube_model(root, save):
    return load_lewm_model(root, save, 'cube')


def load_lewm_model(root, save, task):
    import torch
    from transformers import ViTConfig, ViTModel
    repos = {k: root / 'repos' / k for k in ['le-wm', 'stable-worldmodel', 'stable-pretraining']}
    save('sources.json', {k: {'commit': subprocess.check_output(['git', '-C', str(p), 'rev-parse', 'HEAD'], text=True).strip(),
                             'status': subprocess.check_output(['git', '-C', str(p), 'status', '--porcelain'], text=True)} for k, p in repos.items()})
    checkpoint = root / 'checkpoints/lewm' / ('hf_' + task)
    cfg = json.loads((checkpoint / 'config.json').read_text())
    save('model_config.json', cfg)
    assert digest(checkpoint / 'weights.pt') == WEIGHT_HASHES[task]
    factory = repos['stable-pretraining'] / 'stable_pretraining/backbone/utils.py'
    fn = next(x for x in ast.parse(factory.read_text()).body if isinstance(x, ast.FunctionDef) and x.name == 'vit_hf')
    ns = dict(ViTConfig=ViTConfig, ViTModel=ViTModel, logging=logging, nn=torch.nn,
              _TRANSFORMERS_AVAILABLE=True)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(factory), 'exec'), ns)
    encoder = ns['vit_hf'](**{k: v for k, v in cfg['encoder'].items() if not k.startswith('_')})
    source = repos['stable-worldmodel'] / 'stable_worldmodel/wm/lewm'
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    mod = load('cube_official_module', source / 'module.py')
    cls = load('cube_official_lewm', source / 'lewm.py').LeWM
    def kw(key):
        return {k: v for k, v in cfg[key].items() if not k.startswith('_') and k != 'norm_fn'}
    model = cls(encoder=encoder, predictor=mod.Predictor(**kw('predictor')),
                action_encoder=mod.Embedder(**kw('action_encoder')),
                projector=mod.MLP(**kw('projector'), norm_fn=torch.nn.BatchNorm1d),
                pred_proj=mod.MLP(**kw('pred_proj'), norm_fn=torch.nn.BatchNorm1d))
    match = model.load_state_dict(torch.load(checkpoint / 'weights.pt', map_location='cpu', weights_only=True), strict=True)
    model.eval().requires_grad_(False)
    save('load.json', {'missing': match.missing_keys, 'unexpected': match.unexpected_keys,
                      'encoder': encoder.config.to_dict(), 'adapter': 'official vit_hf AST + direct official model module imports',
                      'hashes': {str(p.relative_to(root)) if p.is_relative_to(root) else p.name: digest(p)
                                 for p in [factory, source / 'lewm.py', source / 'module.py', Path(__file__).resolve()]}})
    print('STRICT LOAD PASS', flush=True)
    return model, cfg
