#!/usr/bin/env python
"""CUDA generation and final MergeKit construction profiling (not CMA-ES cost).

Generation time covers model.generate plus its completion synchronization, with
prefill included and tokenization/loading/warm-up excluded. Count all new token
IDs, including generated EOS/stop-marker IDs. Batch size is fixed at one.
Memory is peak CUDA allocated/reserved BYTES on device 0 after warm-up, including
resident weights, inputs, KV cache and generation temporaries; not total VRAM.
CSV also reports decimal MB: bytes / 1_000_000 (not MiB).
Merge time covers the offline subprocess reading, merging and writing weights.
Use a new output directory for each experiment. No automatic OOM retries.
"""
import argparse
import csv
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import metadata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, RESULTS
import eval_lib
from evaluate_language import atomic_write, runtime_info

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MERGE_RECIPES = {'M1': ('slerp', 'configs/slerp.yml'),
                 'M2': ('linear', 'configs/evo.yml'),
                 'M2n': ('linear', 'configs/evo_n.yml')}
MERGE_FLAGS = ['--cuda', '--copy-tokenizer', '--lazy-unpickle', '--random-seed', '0']


def parse_args(argv=None):
    """Validate subcommand/model selection and generation's batch-one protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command, labels in [('generation', MODELS), ('merge', MERGE_RECIPES)]:
        sub = commands.add_parser(command)
        sub.add_argument('--models', default=','.join(labels), help='comma-separated labels')
        sub.add_argument('--output-dir', type=Path, default=RESULTS / 'profiling' / command)
        if command == 'generation':
            sub.add_argument('--n', type=int, default=20)
            sub.add_argument('--start', type=int, default=0)
            sub.add_argument('--batch-size', type=int, choices=[1], default=1)
            sub.add_argument('--max-new-tokens', type=int, default=80)
        else:
            sub.add_argument('--recipe-dir', type=Path, help='directory of local recipe copies; defaults to original configs')
    args = parser.parse_args(argv)
    allowed = MODELS if args.command == 'generation' else MERGE_RECIPES
    args.models = [label.strip() for label in args.models.split(',')]
    if any(label not in allowed for label in args.models) or len(set(args.models)) != len(args.models):
        parser.error('select unique model labels from: ' + ', '.join(allowed))
    if args.command == 'generation' and (args.n <= 0 or args.start < 0 or args.max_new_tokens <= 0):
        parser.error('n and max-new-tokens must be positive; start must be nonnegative')
    return args


def validate_checkpoint(path):
    """Require config and complete weight files; inspect shard indices without loading weights."""
    path = Path(path)
    if not (path / 'config.json').is_file():
        raise FileNotFoundError(f'Missing checkpoint config: {path}')
    index = next((path / name for name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json')
                  if (path / name).is_file()), None)
    if index:
        weights = [path / name for name in set(json.loads(index.read_text())['weight_map'].values())]
    else:
        weights = [path / name for name in ('model.safetensors', 'pytorch_model.bin')
                   if (path / name).is_file()]
    if not weights or any(not p.is_file() or p.stat().st_size == 0 for p in weights):
        raise FileNotFoundError(f'Missing/incomplete checkpoint weights: {path}')
    return path.resolve()


def cached_checkpoint(identifier):
    """Resolve local paths or cached HF snapshots, never downloading a parent model."""
    path = PROJECT_ROOT / identifier
    if path.exists() or Path(identifier).is_absolute() or identifier.startswith(('.', 'merged_models/')):
        return validate_checkpoint(path)
    from huggingface_hub import snapshot_download
    try:
        snapshot = snapshot_download(identifier, local_files_only=True)
    except OSError as error:
        raise FileNotFoundError(f'Model is not cached: {identifier}') from error
    return validate_checkpoint(snapshot)


def require_cuda():
    """Return torch or fail before any dataset/model/merge work when CUDA is absent."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for hardware profiling')
    return torch


def prepare_output(args, gen):
    """Claim a fresh dedicated directory and record settings, runtime and measurement scope."""
    # A profiling destination must never be a model directory, even if currently empty.
    directory = args.output_dir.resolve()
    protected = [PROJECT_ROOT / 'merged_models']
    protected += [Path(identifier) for _, identifier in MODELS.values() if Path(identifier).is_absolute()]
    if any(directory == p.resolve() or p.resolve() in directory.parents for p in protected):
        raise ValueError('Profiling output must be outside model checkpoint directories')
    directory.mkdir(parents=True, exist_ok=False)
    settings = vars(args).copy()
    settings['output_dir'] = str(directory)
    if settings.get('recipe_dir') is not None:
        settings['recipe_dir'] = str(settings['recipe_dir'].resolve())
    info = dict(settings=settings, runtime=runtime_info(gen), status='started',
                scope=__doc__, memory_unit='bytes', device=0,
                memory_mb_unit='decimal MB', bytes_per_mb=1_000_000,
                environment={key: os.environ[key] for key in ('CUDA_VISIBLE_DEVICES', 'HF_HOME',
                             'HF_HUB_CACHE', 'PYTORCH_CUDA_ALLOC_CONF') if key in os.environ},
                model_identifiers={label: str(MODELS[label][1]) for label in args.models})
    for package in ('mergekit', 'huggingface_hub', 'PyYAML'):
        try:
            info['runtime']['packages'][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            info['runtime']['packages'][package] = None
    atomic_write(directory / 'metadata.json', json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    return directory, info


def save_progress(directory, info, filename, rows):
    """Persist completed rows and metadata after each model using atomic replacements."""
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(directory / filename, stream.getvalue())
    atomic_write(directory / 'metadata.json', json.dumps(info, ensure_ascii=False, indent=2) + '\n')


def generate_once(tok, model, prompt, max_new_tokens, gen, timed=True):
    """Return (new token count, seconds); tokenization/H2D and counting are untimed."""
    encoded = tok([prompt], return_tensors='pt', padding=True).to(model.device)
    prompt_tokens = encoded.input_ids.shape[1]
    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                  top_p=None, top_k=None, pad_token_id=tok.pad_token_id,
                  repetition_penalty=gen.REPETITION_PENALTY, eos_token_id=gen.EOS_TOKEN_IDS,
                  stop_strings=['###'], tokenizer=tok, num_beams=1,
                  num_return_sequences=1, return_dict_in_generate=False)
    with gen.torch.no_grad():
        if timed:
            gen.torch.cuda.synchronize(0)
            start = time.perf_counter()
        output = model.generate(**encoded, **kwargs)
        if timed:
            gen.torch.cuda.synchronize(0)
            elapsed = time.perf_counter() - start
        else:
            elapsed = 0.0
    if output.shape[0] != 1 or output.shape[1] < prompt_tokens:
        raise ValueError('Expected one decoder-only sequence containing prompt and generated IDs')
    return output.shape[1] - prompt_tokens, elapsed


def profile_generation(args):
    """Profile identical validation prompts, loading/cleaning up one model at a time."""
    require_cuda()
    import gen_utils as gen
    try:
        items = eval_lib.mlsum('validation', args.n, start=args.start)
    except IndexError as error:
        raise ValueError('Requested profiling indices exceed the validation dataset') from error
    if len(items) != args.n:
        raise ValueError('Dataset did not return the requested number of profiling articles')
    prompts = [item['prompt'] for item in items]
    paths = {label: cached_checkpoint(str(MODELS[label][1])) for label in args.models}
    directory, info = prepare_output(args, gen)
    info.update(dataset='gullnihal/mlsum_tr', split='validation',
                sample_indices=list(range(args.start, args.start + args.n)),
                prompts_sha256=hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest(),
                dtype=str(gen.default_dtype()),
                generation=dict(do_sample=False, temperature=None, top_p=None, top_k=None,
                                repetition_penalty=gen.REPETITION_PENALTY, eos_token_ids=gen.EOS_TOKEN_IDS,
                                stop_strings=['###'], num_beams=1, num_return_sequences=1,
                                warmup_samples=1, max_new_tokens=args.max_new_tokens, batch_size=1,
                                article_char_limit=1500, one_shot=eval_lib.SHOT_SUM),
                resolved_checkpoints={label: str(path) for label, path in paths.items()})
    atomic_write(directory / 'metadata.json', json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    rows = []
    for label in args.models:
        tok = model = None
        try:
            tok, model = gen.load(str(paths[label]))
            generate_once(tok, model, prompts[0], args.max_new_tokens, gen, timed=False)
            gen.torch.cuda.synchronize(0)
            gen.torch.cuda.reset_peak_memory_stats(0)
            total_tokens, total_seconds = 0, 0.0
            for prompt in prompts:
                tokens, elapsed = generate_once(tok, model, prompt, args.max_new_tokens, gen)
                total_tokens += tokens
                total_seconds += elapsed
            if total_seconds <= 0:
                raise ValueError('Measured generation time must be positive')
            peak_allocated_bytes = gen.torch.cuda.max_memory_allocated(0)
            peak_reserved_bytes = gen.torch.cuda.max_memory_reserved(0)
            rows.append(dict(model_label=label, model_identifier=str(MODELS[label][1]),
                             n_samples=args.n, batch_size=1, dtype=str(model.dtype),
                             generated_tokens=total_tokens, generation_seconds=total_seconds,
                             tokens_per_second=total_tokens / total_seconds,
                             peak_allocated_bytes=peak_allocated_bytes,
                             peak_reserved_bytes=peak_reserved_bytes,
                             peak_allocated_mb=peak_allocated_bytes / 1_000_000,
                             peak_reserved_mb=peak_reserved_bytes / 1_000_000,
                             gpu_name=gen.torch.cuda.get_device_name(0)))
        except Exception as error:
            raise RuntimeError(f'Generation profiling failed for {label} ({MODELS[label][1]}): {error}') from error
        finally:
            tok = model = None
            gc.collect()
            gen.torch.cuda.empty_cache()
        save_progress(directory, info, 'generation_profile.csv', rows)
    info['status'] = 'completed'
    save_progress(directory, info, 'generation_profile.csv', rows)
    return rows


def merge_plan(label, recipe_dir=None):
    """Read an existing recipe and require all cached parents before timing."""
    import yaml
    method, relative = MERGE_RECIPES[label]
    recipe = (Path(recipe_dir).resolve() / Path(relative).name) if recipe_dir is not None else PROJECT_ROOT / relative
    data = yaml.safe_load(recipe.read_text(encoding='utf-8'))
    if data['merge_method'] != method:
        raise ValueError(f'Unexpected merge method in {recipe}')
    parents = [entry['model'] for entry in data['models']]
    if data.get('base_model'):
        parents.append(data['base_model'])
    resolved = {name: str(cached_checkpoint(name)) for name in dict.fromkeys(parents)}
    return recipe, dict(method=method, recipe=str(recipe),
                        recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(),
                        parents=resolved, dtype=data.get('dtype'))


def profile_merge(args):
    """Time complete offline MergeKit invocations; remove only our temporary outputs."""
    torch = require_cuda()
    # runtime_info needs only torch; merging does not import transformers/gen_utils.
    from types import SimpleNamespace
    local = PROJECT_ROOT / '.venv/bin/mergekit-yaml'
    executable = str(local) if os.access(local, os.X_OK) else shutil.which('mergekit-yaml')
    if not executable:
        raise FileNotFoundError('mergekit-yaml executable not found')
    plans = {label: merge_plan(label, getattr(args, 'recipe_dir', None)) for label in args.models}
    directory, info = prepare_output(args, SimpleNamespace(torch=torch))
    environment = os.environ.copy()
    environment.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                       TOKENIZERS_PARALLELISM='false', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                       HF_HUB_DISABLE_XET='1')
    info.update(recipes={label: plan for label, (_, plan) in plans.items()},
                merge_flags=MERGE_FLAGS, cwd=str(PROJECT_ROOT),
                offline_environment={key: environment[key] for key in (
                    'HF_HOME', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE',
                    'TOKENIZERS_PARALLELISM', 'PYTORCH_CUDA_ALLOC_CONF', 'HF_HUB_DISABLE_XET') if key in environment})
    atomic_write(directory / 'metadata.json', json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    rows = []
    for label, (recipe, plan) in plans.items():
        log_path = directory / f'{label}_merge.log'
        with tempfile.TemporaryDirectory(prefix=f'{label}_merge_', dir=directory) as temporary:
            output = Path(temporary) / 'checkpoint'  # Does not exist: no skip/overwrite path.
            command = [executable, str(recipe), str(output), *MERGE_FLAGS]
            info['recipes'][label]['command'] = command
            atomic_write(directory / 'metadata.json', json.dumps(info, ensure_ascii=False, indent=2) + '\n')
            with log_path.open('x', encoding='utf-8') as log:
                start = time.perf_counter()
                result = subprocess.run(command, cwd=PROJECT_ROOT, env=environment,
                                        stdout=log, stderr=subprocess.STDOUT, check=False)
                seconds = time.perf_counter() - start
            if result.returncode != 0:
                raise RuntimeError(f'Merge failed for {label}, exit {result.returncode}; see {log_path}')
            validate_checkpoint(output)  # A successful exit without weights is not a successful merge.
            if seconds <= 0:
                raise ValueError('Measured merge time must be positive')
        rows.append(dict(model_label=label, merge_method=plan['method'], recipe_path=str(recipe),
                         merging_seconds=seconds))
        save_progress(directory, info, 'merge_profile.csv', rows)
    info['status'] = 'completed'
    save_progress(directory, info, 'merge_profile.csv', rows)
    return rows


def main(argv=None):
    """Dispatch independent profiling experiments and report failures without fallback."""
    args = parse_args(argv)
    try:
        rows = profile_generation(args) if args.command == 'generation' else profile_merge(args)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as error:
        print(f'Hardware profiling failed: {error}', file=sys.stderr)
        raise SystemExit(1)
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == '__main__':
    main()
