"""Terminal orchestration; measurements remain in the existing experiment scripts.

Completed stages are reused only when their saved file hashes still match.
Language batches can resume; other interrupted outputs require manual review
and a new output directory. Recorded results/l4_01 is never a runtime target.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from common import ROOT, RESULTS, MODELS, MERGED
from evaluate_language import atomic_write, read_checkpoint
import analyze_language as analysis

LABELS = list(MODELS)
MERGED_LABELS = ['M1', 'M2', 'M2n']


def fingerprints(paths):
    files = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'Missing stage output/input: {path}')
        if path.is_dir():
            files.extend(p for p in path.rglob('*') if p.is_file())
        else:
            files.append(path)
    return {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def stage(state, journal, name, outputs, action, validate=lambda: None, resumable=False):
    """Persist completion only after schema validation; reject altered/incomplete reuse."""
    saved = state['completed'].get(name)
    if saved is not None:
        if fingerprints(outputs) != saved:
            raise ValueError(f'Completed stage changed: {name}; preserve it and use a new output directory')
        validate()
        print(f'[reuse] {name}', flush=True)
        return
    if not resumable and any(p.exists() for p in outputs):
        raise FileExistsError(f'Unfinished/unmanaged {name} outputs exist; review and use a new output directory')
    action()
    validate()
    state['completed'][name] = fingerprints(outputs)
    atomic_write(journal, json.dumps(state, indent=2) + '\n')


def check_verification(path):
    rows = analysis.indexed_models(analysis.read_json(path), 'model_label', MERGED_LABELS[1:])
    for row in rows.values():
        if row['tolerance'] != .01 or analysis.integer(row['n_tensors'], 'verified tensors', 1) < 1:
            raise ValueError('Incomplete real-weight verification')
        analysis.number(row['max_rel_err'], 'max relative tensor error', 0, .01)
        analysis.number(row['mean_rel_err'], 'mean relative tensor error', 0, row['max_rel_err'])


def check_language(directory, n):
    meta = analysis.read_json(directory / 'metadata.json')['config']
    if meta['split'] != 'test' or meta['sample_indices'] != list(range(n)) or meta['dtype'] != 'torch.bfloat16':
        raise ValueError('Language subset/precision differs from notebook')
    expected = dict(batch_size=20, max_new_tokens=80, do_sample=False, chat_template=False, stop_strings=['###'])
    if any(meta['generation'][k] != v for k, v in expected.items()):
        raise ValueError('Language generation settings differ from notebook')
    table = analysis.indexed_models(analysis.read_csv(directory / 'language_results.csv', ['model_label', 'n_articles', 'chrfpp']), 'model_label')
    first = [json.loads(line) for line in (directory / 'B1_articles.jsonl').read_text().splitlines()]
    if len(first) != n:
        raise ValueError('Incomplete language articles')
    items = [dict(reference=row['reference_summary']) for row in first]
    for label, row in table.items():
        if analysis.integer(row['n_articles'], 'articles') != n:
            raise ValueError('Incomplete language score table')
        analysis.number(row['chrfpp'], 'corpus chrF++', 0, 100)
        if len(read_checkpoint(directory / f'{label}_articles.jsonl', label, items, 0, 20)) != n:
            raise ValueError('Incomplete language checkpoint')
        if n == 20 and analysis.number(row['empty_prediction_rate'], 'empty rate', 0, 1) == 1:
            raise ValueError('Pilot contains an entirely empty model output')


def execute(arguments, env):
    subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, env=env, check=True)


def run(args):
    out = args.output_dir.resolve()
    recorded = (RESULTS / 'l4_01').resolve()
    if out == recorded or recorded in out.parents:
        raise ValueError('Recorded L4 results are read-only; select a new output directory')
    if args.analysis_only and (args.allow_downloads or not args.input_dir):
        raise ValueError('--analysis-only requires --input-dir and forbids --allow-downloads')
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    code = list((ROOT / 'scripts').glob('*.py')) + list((ROOT / 'tests').glob('*.py'))
    config = dict(mode='figures' if args.analysis_only else 'experiments', source=str(args.input_dir.resolve()) if args.input_dir else None,
                  implementation=fingerprints(code), allow_downloads=args.allow_downloads, recipe_dir=str(args.recipe_dir.resolve()))
    if args.analysis_only:
        source_files = [p for p in (args.input_dir / 'analysis').glob('*/*') if p.suffix in ('.csv', '.json')]
        config['source_tables'] = fingerprints(source_files)
    journal = out / 'pipeline_state.json'
    if journal.exists():
        state = analysis.read_json(journal)
        if state['config'] != config:
            raise ValueError('Existing pipeline settings/code/inputs differ; use a new output directory')
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError('Nonempty unmanaged output directory; use a new output directory')
        out.mkdir(parents=True, exist_ok=True)
        state = dict(config=config, completed={})
        atomic_write(journal, json.dumps(state, indent=2) + '\n')
    if args.analysis_only:
        # Return before importing preparation/torch or dispatching any experiment.
        stage(state, journal, 'figures', [out / 'analysis'], lambda: execute([
            'scripts/analyze_language.py', 'figures', '--recorded-dir', args.input_dir,
            '--output-dir', out / 'analysis'], env))
        return

    from prepare_language_models import require_bf16_cuda, usable
    require_bf16_cuda()
    experiment_env = env.copy()
    if args.allow_downloads:
        experiment_env.update(HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0', HF_DATASETS_OFFLINE='0')
    prepare = ['scripts/prepare_language_models.py', '--recipe-dir', args.recipe_dir, '--report', out / 'preparation.json']
    if args.allow_downloads:
        prepare.append('--download')
    if args.repair_incomplete:
        prepare.append('--repair-incomplete')
    stage(state, journal, 'preparation', [out / 'preparation.json', args.recipe_dir], lambda: execute(prepare, experiment_env),
          lambda: [usable(MERGED / name) for name in ('zero9_tr', 'slerp', 'evo', 'evo_n')], resumable=True)
    stage(state, journal, 'unit_tests', [], lambda: execute(['-m', 'pytest', '-p', 'no:capture', '-p', 'no:cacheprovider', 'tests', '-q'], env))
    verification = out / 'layer_merger_verification.json'
    stage(state, journal, 'verification', [verification], lambda: execute(['scripts/verify_block_merge.py', '--output', verification], env),
          lambda: check_verification(verification))
    for experiment, n in [('pilot', 20), ('final', 250)]:
        target = out / 'language' / experiment
        command = ['scripts/evaluate_language.py', '--models', ','.join(LABELS), '--n', str(n), '--start', '0',
                   '--batch-size', '20', '--max-new-tokens', '80', '--output-dir', out / 'language', '--experiment', experiment]
        if (target / 'metadata.json').exists():
            command.append('--resume')
        stage(state, journal, experiment, [target], lambda command=command: execute(command, experiment_env),
              lambda target=target, n=n: check_language(target, n), resumable=True)
    profiles = {'generation': [], 'merge': []}
    for command, labels in [('generation', LABELS), ('merge', MERGED_LABELS)]:
        for repeat in range(1, 4):
            order = labels[repeat - 1:] + labels[:repeat - 1]
            dest = out / 'profiling' / f'{command}_{repeat:02d}'

            def profile(command=command, order=order, dest=dest):
                with tempfile.TemporaryDirectory(prefix='harman-profile-', dir=ROOT) as temporary:
                    local = Path(temporary) / 'run'
                    call = ['scripts/profile_efficiency.py', command, '--models', ','.join(order), '--output-dir', local]
                    call += (['--n', '20', '--start', '0', '--batch-size', '1', '--max-new-tokens', '80'] if command == 'generation'
                             else ['--recipe-dir', args.recipe_dir])
                    execute(call, env)
                    analysis.profile_run(local, command)
                    shutil.copytree(local, dest)

            def validate_profile(dest=dest, command=command, order=order):
                _, meta = analysis.profile_run(dest, command)
                if meta['settings']['models'] != order:
                    raise ValueError('Profiling rotation differs from executed notebook')
            stage(state, journal, f'{command}_{repeat}', [dest], profile, validate_profile)
            profiles[command].append(dest)
    analyses = [
        ('convergence_01', ['convergence', '--results-dir', RESULTS, '--logs-dir', ROOT / 'logs']),
        ('comparison_bootstrap_01', ['compare', '--code-results', RESULTS / 'code_results.csv', '--language-dir', out / 'language/final',
                                     '--bootstrap', '--resamples', '1000', '--seed', '0']),
        ('efficiency_01', ['efficiency', '--generation-dirs', *profiles['generation'], '--merge-dirs', *profiles['merge']])]
    for name, command in analyses:
        target = out / 'analysis' / name
        stage(state, journal, name, [target], lambda command=command, target=target: execute([
            'scripts/analyze_language.py', *command, '--output-dir', target], env))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=RESULTS / 'runs/run_01')
    parser.add_argument('--recipe-dir', type=Path, default=MERGED / 'local_merge_recipes')
    parser.add_argument('--analysis-only', action='store_true')
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--allow-downloads', action='store_true', help='explicitly allow experiment model/dataset downloads; never in analysis-only mode')
    parser.add_argument('--repair-incomplete', action='store_true')
    run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
