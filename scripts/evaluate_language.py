#!/usr/bin/env python
"""Resumable MLSUM-TR test evaluation; pilot/final runs use separate directories.

Each generation batch is an atomic JSONL checkpoint. Run one process per output
directory, and use unchanged model checkpoints when resuming an experiment.
"""
import argparse
import csv
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, RESULTS
import eval_lib


def parse_args(argv=None):
    """Parse and validate CLI arguments without loading datasets or models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', default=','.join(MODELS), help='comma-separated labels')
    parser.add_argument('--n', type=int, default=250, help='number of test articles')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--batch-size', '--bs', type=int, default=20)
    parser.add_argument('--max-new-tokens', type=int, default=80)
    parser.add_argument('--output-dir', type=Path, default=RESULTS / 'language')
    parser.add_argument('--experiment', choices=['pilot', 'final'], default='final')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    args.models = [label.strip() for label in args.models.split(',')]
    if not args.models or any(label not in MODELS for label in args.models):
        parser.error('models must be selected from: ' + ', '.join(MODELS))
    if len(set(args.models)) != len(args.models):
        parser.error('duplicate model labels are not allowed')
    if args.n <= 0 or args.start < 0 or args.batch_size <= 0 or args.max_new_tokens <= 0:
        parser.error('n, batch-size and max-new-tokens must be positive; start must be nonnegative')
    return args


def load_items(args):
    """Return exactly the requested test subset, preserving dataset order."""
    try:
        items = eval_lib.mlsum('test', args.n, start=args.start)
    except IndexError as error:
        raise ValueError(f'Requested test indices {args.start}..{args.start + args.n - 1} exceed the dataset') from error
    if len(items) != args.n:
        raise ValueError('Dataset returned fewer articles than requested')
    if any(not isinstance(item.get(key), str) for item in items for key in ('prompt', 'reference')):
        raise ValueError('Dataset prompts and references must be strings')
    return items


def experiment_config(args, items, gen):
    """Build the configuration that must match exactly on resume."""
    subset = json.dumps(items, ensure_ascii=False, sort_keys=True).encode('utf-8')
    return dict(
        schema_version=1, experiment=args.experiment,
        dataset='gullnihal/mlsum_tr', split='test',
        sample_indices=list(range(args.start, args.start + args.n)),
        subset_sha256=hashlib.sha256(subset).hexdigest(),
        models={label: str(MODELS[label][1]) for label in args.models},
        generation=dict(batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                        stop_strings=['###'], do_sample=False, temperature=None,
                        top_p=None, top_k=None, repetition_penalty=gen.REPETITION_PENALTY,
                        eos_token_ids=gen.EOS_TOKEN_IDS, article_char_limit=1500,
                        one_shot=eval_lib.SHOT_SUM, chat_template=False),
        dtype=str(gen.default_dtype()), metric=dict(name='chrF++', word_order=2, scale='0-100'),
    )


def runtime_info(gen):
    """Record package/runtime versions and device information without inference."""
    versions = {}
    for name in ('torch', 'transformers', 'accelerate', 'datasets', 'sacrebleu'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    cuda = gen.torch.cuda
    return dict(utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                platform=platform.platform(), packages=versions,
                cuda_version=gen.torch.version.cuda,
                gpu=cuda.get_device_name(0) if cuda.is_available() else None,
                argv=sys.argv)


def atomic_write(path, text):
    """Replace an owned output atomically; a disconnect retains the previous file."""
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def prepare_output(directory, config, resume, gen):
    """Create experiment metadata or reject an incompatible/orphaned checkpoint."""
    path = directory / 'metadata.json'
    if path.exists():
        if not resume:
            raise FileExistsError(f'{directory} already contains an experiment; use --resume or a new output directory')
        saved = json.loads(path.read_text(encoding='utf-8'))
        if saved.get('config') != config:
            raise ValueError('Incompatible checkpoint: model, subset, dtype or generation settings differ')
    else:
        if resume:
            raise FileNotFoundError(f'Cannot resume without {path}')
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f'Refusing to overwrite nonempty directory: {directory}')
        saved = dict(config=config, runtime_sessions=[])
    directory.mkdir(parents=True, exist_ok=True)
    saved['runtime_sessions'].append(runtime_info(gen))
    atomic_write(path, json.dumps(saved, ensure_ascii=False, indent=2) + '\n')


def article_record(index, label, reference, raw):
    """Return one aligned, cleaned article record (including empty predictions)."""
    if not isinstance(raw, str):
        raise ValueError('Every generated prediction must be a string, including empty predictions')
    cleaned = eval_lib.clean_text(raw)
    return dict(sample_index=index, model_label=label, reference_summary=reference,
                raw_generated_summary=raw, cleaned_generated_summary=cleaned,
                prediction_word_count=len(cleaned.split()), reference_word_count=len(reference.split()))


def read_checkpoint(path, label, items, start, batch_size):
    """Read a contiguous prefix; reject duplicates, gaps, corruption or misalignment."""
    if not path.exists():
        return []
    try:
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        if len(rows) > len(items) or (len(rows) < len(items) and len(rows) % batch_size):
            raise ValueError('Checkpoint must end at a completed generation batch')
        for offset, row in enumerate(rows):
            expected = article_record(start + offset, label, items[offset]['reference'], row['raw_generated_summary'])
            if row != expected:
                raise ValueError('Duplicate, missing, reordered or inconsistent article record')
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f'Invalid checkpoint {path}: {error}') from error
    return rows


def score_model(label, rows):
    """Calculate ONE corpus score over all rows, and descriptive length statistics."""
    n = len(rows)
    return dict(model_label=label, model_identifier=str(MODELS[label][1]), n_articles=n,
                chrfpp=eval_lib.chrfpp([r['cleaned_generated_summary'] for r in rows],
                                      [r['reference_summary'] for r in rows]),
                mean_prediction_word_count=sum(r['prediction_word_count'] for r in rows) / n,
                mean_reference_word_count=sum(r['reference_word_count'] for r in rows) / n,
                empty_prediction_rate=sum(not r['cleaned_generated_summary'] for r in rows) / n)


def write_results(directory, results):
    """Write one CSV row per fully evaluated model; partial models have no score."""
    if not results:
        return
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
    atomic_write(directory / 'language_results.csv', stream.getvalue())


def check_model_path(label):
    """Fail clearly for absent local checkpoints; HF IDs are resolved by load()."""
    identifier = str(MODELS[label][1])
    path = Path(identifier)
    if path.is_absolute() or identifier.startswith('.'):
        weights = list(path.glob('*.safetensors')) + list(path.glob('pytorch_model*.bin'))
        if not (path / 'config.json').is_file() or not weights:
            raise FileNotFoundError(f'Missing model checkpoint {label}: {identifier} (config.json and weights required)')


def evaluate(args):
    """Evaluate selected models sequentially, checkpointing after every batch."""
    import gen_utils as gen

    items = load_items(args)
    config = experiment_config(args, items, gen)
    directory = args.output_dir / args.experiment
    prepare_output(directory, config, args.resume, gen)
    # Validate all saved predictions before loading any model.
    checkpoints = {label: read_checkpoint(directory / f'{label}_articles.jsonl', label,
                                          items, args.start, args.batch_size) for label in args.models}
    for label, rows in checkpoints.items():
        if len(rows) < len(items):
            check_model_path(label)
    results = []
    for label, rows in checkpoints.items():
        if len(rows) < len(items):
            tok = model = None
            try:
                try:
                    tok, model = gen.load(str(MODELS[label][1]))
                except (OSError, ValueError) as error:
                    raise RuntimeError(f'Cannot load model {label}: {MODELS[label][1]}: {error}') from error
                for offset in range(len(rows), len(items), args.batch_size):
                    batch = items[offset:offset + args.batch_size]
                    predictions = gen.generate(tok, model, [item['prompt'] for item in batch],
                                               max_new_tokens=args.max_new_tokens, bs=args.batch_size,
                                               stop_strings=['###'], desc=f'{label}:mlsum-test')
                    if len(predictions) != len(batch):
                        raise ValueError(f'{label}: prediction count differs from article count')
                    new_rows = [article_record(args.start + offset + i, label, item['reference'], raw)
                                for i, (item, raw) in enumerate(zip(batch, predictions))]
                    rows.extend(new_rows)
                    atomic_write(directory / f'{label}_articles.jsonl',
                                 ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
            finally:
                # gen_utils.free() alone cannot drop references in this caller.
                tok = model = None
                gc.collect()
                gen.torch.cuda.empty_cache()
        result = score_model(label, rows)
        results.append(result)
        write_results(directory, results)
        print(f"{label}: n={result['n_articles']} corpus chrF++={result['chrfpp']:.4f}", flush=True)
    return results


def main(argv=None):
    """CLI entry point; failures leave completed batch checkpoints available."""
    args = parse_args(argv)
    try:
        evaluate(args)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f'Language evaluation failed: {error}', file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
