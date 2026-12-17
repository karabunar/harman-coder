#!/usr/bin/env python
"""Prepare the notebook's five checkpoints. Cache-only unless --download is explicit.

B2 normalization changes config/tokenizer files, never weights. Incomplete
targets are retained under a quarantine name only after a replacement succeeds.
Original recipes are read-only; offline MergeKit receives resolved local copies.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from common import CODE_ID, MERGED, CONFIGS
from evaluate_language import atomic_write
from profile_efficiency import MERGE_FLAGS, MERGE_RECIPES, PROJECT_ROOT, validate_checkpoint

PATTERNS = ['*.json', '*.safetensors', '*.txt', '*.model', '*.tiktoken', '*.jinja']
NORMALIZED_FILES = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                    'vocab.json', 'merges.txt', 'added_tokens.json', 'tokenizer.model', 'chat_template.jinja']
PUBLISHED = {'zero9_tr': 'zero9tech/Qwen2.5-Coder-3B-Data-Science-Insight-TR-7.6K',
             'evo': 'karabunar/Harman-Coder-3B-M2', 'evo_n': 'karabunar/Harman-Coder-3B-M2n'}


def usable(path):
    """Check the repository's weight schema and required Qwen tokenizer assets."""
    path = validate_checkpoint(path)
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
        if not (path / name).is_file():
            raise FileNotFoundError(f'Missing tokenizer asset: {path / name}')
        if not isinstance(json.loads((path / name).read_text()), dict):
            raise ValueError(f'Invalid checkpoint JSON: {path / name}')
    return path


def snapshot(identifier, download=False):
    from huggingface_hub import snapshot_download
    return usable(snapshot_download(identifier, local_files_only=not download, allow_patterns=PATTERNS))


def publish(staged, target, repair=False):
    """Install a validated staged checkpoint, retaining any incomplete original."""
    usable(staged)
    if target.exists():
        if not repair:
            raise FileExistsError(f'Incomplete target retained: {target}; use --repair-incomplete')
        target.rename(target.with_name(f'{target.name}_incomplete_{time.time_ns()}'))
    shutil.move(str(staged), str(target))
    return usable(target)


def ensure_model(name, download=False, repair=False):
    target = MERGED / name
    if target.exists():
        try:
            return usable(target)
        except (OSError, ValueError, KeyError):
            if not repair:
                raise FileExistsError(f'Incomplete checkpoint retained: {target}; use --repair-incomplete')
    source = snapshot(PUBLISHED[name], download)
    with tempfile.TemporaryDirectory(prefix=f'prepare_{name}_', dir=MERGED) as temporary:
        staged = Path(temporary) / name
        shutil.copytree(source, staged)
        return publish(staged, target, repair)


def normalize_b2(code, tr):
    """Preserve original B2 config assets before applying the notebook's B1 copies."""
    marker = tr / '.harman_normalized'
    names = [name for name in NORMALIZED_FILES if (code / name).is_file()]
    if marker.exists():
        if any(not (tr / name).is_file() or (tr / name).read_bytes() != (code / name).read_bytes() for name in names):
            raise ValueError('B2 normalization marker disagrees with cached B1 config/tokenizer; review manually')
        return
    backup = tr / '_orig'
    backup.mkdir(exist_ok=True)
    for name in names:
        if (tr / name).is_file() and not (backup / name).exists():
            shutil.copy2(tr / name, backup / name)
        shutil.copy2(code / name, tr / name)
    usable(tr)
    marker.write_text('B1 config/tokenizer; B2 weights unchanged\n')


def local_recipes(code, tr, directory):
    """Replace parent identifiers only; preserve every original merging coefficient."""
    import yaml
    directory.mkdir(parents=True, exist_ok=True)
    parents = {CODE_ID: str(code.resolve()), 'merged_models/zero9_tr': str(tr.resolve())}
    for _, relative in MERGE_RECIPES.values():
        name = Path(relative).name
        data = yaml.safe_load((CONFIGS / name).read_text())
        for entry in data['models']:
            entry['model'] = parents[entry['model']]
        if data.get('base_model'):
            data['base_model'] = parents[data['base_model']]
        text = yaml.safe_dump(data, sort_keys=False)
        target = directory / name
        if target.exists() and target.read_text() != text:
            raise FileExistsError(f'Different local recipe exists: {target}; select a new --recipe-dir')
        if not target.exists():
            atomic_write(target, text)
    return directory


def require_bf16_cuda():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Equivalent experiments require CUDA with native BF16 support')


def build_m1(recipe_dir, repair=False):
    target = MERGED / 'slerp'
    if target.exists():
        try:
            return usable(target)
        except (OSError, ValueError, KeyError):
            if not repair:
                raise FileExistsError(f'Incomplete M1 retained: {target}; use --repair-incomplete')
    require_bf16_cuda()
    local = PROJECT_ROOT / '.venv/bin/mergekit-yaml'
    executable = str(local) if os.access(local, os.X_OK) else shutil.which('mergekit-yaml')
    if not executable:
        raise FileNotFoundError('mergekit-yaml not found')
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    with tempfile.TemporaryDirectory(prefix='prepare_slerp_', dir=MERGED) as temporary:
        staged = Path(temporary) / 'slerp'
        subprocess.run([executable, str(recipe_dir / 'slerp.yml'), str(staged), *MERGE_FLAGS],
                       cwd=PROJECT_ROOT, env=env, check=True)
        return publish(staged, target, repair)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='explicitly permit HF model downloads')
    parser.add_argument('--repair-incomplete', action='store_true', help='retain incomplete targets and install validated replacements')
    parser.add_argument('--recipe-dir', type=Path, default=MERGED / 'local_merge_recipes')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args(argv)
    if args.report and args.report.exists():
        raise FileExistsError(f'Report exists: {args.report}')
    if args.recipe_dir.resolve() == CONFIGS.resolve():
        raise ValueError('Local recipes must not overwrite original configs')
    MERGED.mkdir(parents=True, exist_ok=True)
    code = snapshot(CODE_ID, args.download)
    tr = ensure_model('zero9_tr', args.download, args.repair_incomplete)
    normalize_b2(code, tr)
    for name in ('evo', 'evo_n'):
        ensure_model(name, args.download, args.repair_incomplete)
    recipes = local_recipes(code, tr, args.recipe_dir.resolve())
    build_m1(recipes, args.repair_incomplete)
    report = dict(status='completed', B1=str(code), B2=str(tr), recipe_dir=str(recipes),
                  published_models=PUBLISHED, downloaded_allowed=args.download)
    if args.report:
        atomic_write(args.report, json.dumps(report, indent=2) + '\n')
    print('B1, B2, M1, M2, M2n ready; original recipes and model weights preserved.')


if __name__ == '__main__':
    main()
