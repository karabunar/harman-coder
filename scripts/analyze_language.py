#!/usr/bin/env python
"""Offline convergence (primary), empirical 2D Pareto (primary), and supplementary analyses.

M2n and its comparisons are exploratory. Different search validation protocols
must not be ranked by absolute fitness. Recorded RTX A4000 generation durations
exclude preparation, generation 0, reranking and final MergeKit construction.
Bootstrap intervals including zero establish neither equivalence nor no loss.
Inputs are read-only; each command requires a new analysis output directory.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, RESULTS, LOGS
import eval_lib
from evaluate_language import article_record, atomic_write
from profile_efficiency import MERGE_FLAGS, MERGE_RECIPES

LABELS = tuple(MODELS)
PAIRS = [('M2', 'M1'), ('M2', 'B2'), ('M2n', 'M1'), ('M2n', 'B2')]
NAMES = {'B1': 'B1: code parent', 'B2': 'B2: Turkish parent', 'M1': 'M1: SLERP',
         'M2': 'M2: primary evolutionary', 'M2n': 'M2n: exploratory'}
COLORS = dict(zip(LABELS, ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#806400']))


def number(value, name, low=None, high=None):
    """Parse a finite scalar and enforce its scientific units/range."""
    value = float(value)
    if not math.isfinite(value) or (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f'{name}: invalid value {value}')
    return value


def integer(value, name, low=0):
    """Parse integral counts/indices without silently truncating fractions."""
    parsed = number(value, name, low)
    if parsed != int(parsed) or isinstance(value, bool):
        raise ValueError(f'{name}: expected integer')
    return int(parsed)


def read_csv(path, required):
    """Read a nonempty CSV with unique headers and required named columns."""
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames) or not set(required) <= set(reader.fieldnames):
            raise ValueError(f'{path}: missing/duplicate columns; require {required}')
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f'{path}: empty or malformed CSV')
    return rows


def read_json(path):
    """Read local JSON metadata without touching experimental sources."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def indexed_models(rows, key, expected=LABELS):
    """Require exactly one row per expected label; ignore row ordering."""
    labels = [row[key] for row in rows]
    if len(set(labels)) != len(labels) or set(labels) != set(expected):
        raise ValueError(f'Missing, duplicate or unexpected model labels: {labels}; expected {list(expected)}')
    return {row[key]: row for row in rows}


def write_csv(path, rows):
    """Serialize numerical results, using blank cells for unavailable values."""
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, stream.getvalue())


def new_output(path, metadata):
    """Claim a new dedicated directory; existing directories are never overwritten."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    atomic_write(path / 'metadata.json', json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    return path


def pyplot():
    """Load the non-interactive plotting backend only when plots are requested."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def save_plot(fig, path):
    """Save a publication-resolution PNG and release the figure."""
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    pyplot().close(fig)


def bar_plot(rows, field, ylabel, title, path, sd_field=None):
    """Plot labeled model bars; show SD only when repeated measurements exist."""
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, row in enumerate(rows):
        label = row['model_label']
        ax.bar(i, row[field], color=COLORS[label], label=NAMES[label])
        if sd_field and row[sd_field] is not None:
            ax.errorbar(i, row[field], yerr=row[sd_field], color='black', capsize=4)
    ax.set(xticks=range(len(rows)), xticklabels=[r['model_label'] for r in rows], ylabel=ylabel, title=title)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1))
    save_plot(fig, path)


def search_statistics(path, generations=10, population=8):
    """Validate candidates/formula; return generation summaries and the earliest best row."""
    rows = read_csv(path, ['gen', 'idx', 'fitness', 'pass1_val', 'chrf_val', 'ser_val', 'w'])
    seen = set()
    for row in rows:
        row['gen'] = integer(row['gen'], 'generation')
        row['idx'] = integer(row['idx'], 'candidate index', -1)
        key = row['gen'], row['idx']
        if key in seen:
            raise ValueError(f'Duplicate candidate {key}')
        seen.add(key)
        for field in ('pass1_val', 'chrf_val', 'ser_val'):
            row[field] = number(row[field], field, 0, 100)
        row['fitness'] = number(row['fitness'], 'fitness', -20, 100)
        expected = .6 * row['pass1_val'] + .4 * row['chrf_val'] - .2 * row['ser_val']
        if not math.isclose(row['fitness'], expected, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f'Fitness formula mismatch at {key}')
        weights = json.loads(row['w'])
        if len(weights) != 6:
            raise ValueError('Expected six search weights')
        row['w'] = [number(w, 'weight', 0, 1) for w in weights]
    expected_keys = {(0, -1)} | {(g, i) for g in range(1, generations + 1) for i in range(population)}
    if seen != expected_keys:
        raise ValueError('Unexpected generations/population sizes or missing candidates')
    rows.sort(key=lambda row: (row['gen'], row['idx']))
    if rows[0]['w'] != [0.5] * 6:
        raise ValueError('Generation 0 must be the uniform reference')
    summaries, cumulative = [], -math.inf
    for generation in range(generations + 1):
        values = [r['fitness'] for r in rows if r['gen'] == generation]
        cumulative = max(cumulative, max(values))
        summaries.append(dict(generation=generation, n_candidates=len(values),
                              generation_best=max(values), generation_mean=statistics.mean(values),
                              best_so_far=cumulative))
    return summaries, max(rows, key=lambda row: row['fitness']), rows


def search_durations(path, generations=10):
    """Extract each recorded generation duration exactly once; never fill gaps."""
    durations = {}
    text = Path(path).read_text(encoding='utf-8')
    for generation, seconds in re.findall(r'== gen (\d+) done in ([^\s]+)s\b', text):
        generation = integer(generation, 'duration generation', 1)
        if generation in durations:
            raise ValueError(f'Duplicate duration for generation {generation}')
        durations[generation] = number(seconds, 'recorded generation seconds', 0)
    if set(durations) != set(range(1, generations + 1)):
        raise ValueError(f'{path}: incomplete/unexpected recorded generation durations')
    return durations


def rerank_records(best, search_rows):
    """Keep fresh 40+40 reranking separate and cross-check against search candidates."""
    if best['fresh_split'] != {'mbpp': [50, 90], 'mlsum_val': [50, 90]}:
        raise ValueError('Unexpected M2n fresh reranking subset')
    candidates = {(r['gen'], r['idx']): r for r in search_rows}
    rows, seen = [], set()
    for item in best['revalidation']:
        key = integer(item['gen'], 'rerank generation', 1), integer(item['idx'], 'rerank candidate')
        if key in seen or key not in candidates:
            raise ValueError('Duplicate or unknown reranking candidate')
        seen.add(key)
        source = candidates[key]
        if item['w'] != source['w'] or not math.isclose(number(item['search_fitness'], 'search fitness'), source['fitness'], abs_tol=1e-8):
            raise ValueError('Reranking/search candidate mismatch')
        metrics = [number(item[k], k, 0, 100) for k in ('fresh_pass1', 'fresh_chrf', 'fresh_ser')]
        fresh = number(item['fresh_fitness'], 'fresh fitness', -20, 100)
        if not math.isclose(fresh, .6 * metrics[0] + .4 * metrics[1] - .2 * metrics[2], abs_tol=1e-8):
            raise ValueError('Fresh fitness formula mismatch')
        rows.append(dict(model_label='M2n', generation=key[0], candidate=key[1],
                         search_fitness=source['fitness'], fresh_reranking_fitness=fresh,
                         fresh_pass1=metrics[0], fresh_chrf=metrics[1], fresh_ser=metrics[2],
                         n_fresh_per_dataset=40, exploratory=True))
    if len(rows) != 3 or not any(r['fresh_reranking_fitness'] == best['fresh_fitness'] and
                                 candidates[(r['generation'], r['candidate'])]['w'] == best['w'] for r in rows):
        raise ValueError('Invalid M2n reranking champion')
    if best['fresh_fitness'] != max(r['fresh_reranking_fitness'] for r in rows):
        raise ValueError('Reranking champion is not the fresh best')
    return rows


def convergence(args):
    """Analyze existing search CSV/text records, independently of future test results."""
    seeds_path = args.results_dir / 'search_seeds.json'
    seeds = read_json(seeds_path) if seeds_path.exists() else {}
    data, summaries, costs = {}, [], []
    for label, suffix, nval in [('M2', '', 15), ('M2n', '_n', 50)]:
        stats, best, candidates = search_statistics(args.results_dir / f'evo_log{suffix}.csv')
        durations = search_durations(args.logs_dir / f'evo_search{suffix}.log')
        record = seeds.get(label, {})
        if record and (record['popsize'] != 8 or record['generations'] != 10):
            raise ValueError('Seed record disagrees with expected search protocol')
        seed = integer(record['effective_seed'], 'effective seed', 1) if record else None
        initial = stats[0]['generation_best']
        summaries.append(dict(model_label=label, n_validation_per_dataset=nval,
                              effective_seed=seed, initial_fitness=initial, best_fitness=best['fitness'],
                              absolute_improvement=best['fitness'] - initial, best_generation=best['gen'],
                              best_candidate=best['idx'], exploratory=label == 'M2n'))
        costs.append(dict(model_label=label, metric='recorded CMA-ES generation time',
                          generations='1-10', n_generations=len(durations), recorded_seconds=sum(durations.values()),
                          hardware='RTX A4000 (historical)', excludes='preparation;generation 0;reranking;final construction'))
        data[label] = stats, candidates, durations
    primary = read_json(args.results_dir / 'evo_best.json')
    primary_candidate = next(r for r in data['M2'][1] if r['gen'] == summaries[0]['best_generation'] and r['idx'] == summaries[0]['best_candidate'])
    if (primary['gen'], primary['idx'], primary['w']) != (primary_candidate['gen'], primary_candidate['idx'], primary_candidate['w']) or not math.isclose(primary['fitness'], summaries[0]['best_fitness'], abs_tol=1e-8):
        raise ValueError('M2 best record disagrees with search CSV')
    if (primary['gamma'], primary['delta'], primary['nval']) != (.6, .2, 15):
        raise ValueError('Unexpected M2 fitness/validation protocol')
    reranking = rerank_records(read_json(args.results_dir / 'evo_best_n.json'), data['M2n'][1])
    plt = pyplot()
    output = new_output(args.output_dir, dict(analysis='convergence', source_results=str(args.results_dir),
                        source_logs=str(args.logs_dir), interpretation=__doc__,
                        requested_seed_M2=primary.get('seed'), effective_seeds=seeds))
    for label, (stats, _, durations) in data.items():
        write_csv(output / f'{label}_convergence.csv', stats)
        write_csv(output / f'{label}_generation_times.csv', [dict(generation=g, recorded_seconds=s) for g, s in sorted(durations.items())])
        plot_convergence(label, stats, output)
    write_csv(output / 'convergence_summary.csv', summaries)
    write_csv(output / 'search_cost.csv', costs)
    write_csv(output / 'M2n_reranking.csv', reranking)


def final_comparison(code_path, language_dir):
    """Join final completion-mode code scores and aligned 250-article language outputs."""
    if Path(code_path).name != 'code_results.csv':
        raise ValueError('Use completion-mode code_results.csv, not chat-control results')
    code = indexed_models(read_csv(code_path, ['label', 'he_n', 'he_pass_at_1', 'he_syntax_error_pct']), 'label')
    config = read_json(language_dir / 'metadata.json')['config']
    if (config['experiment'], config['dataset'], config['split']) != ('final', 'gullnihal/mlsum_tr', 'test'):
        raise ValueError('Require final MLSUM-TR test results; pilot/validation inputs are forbidden')
    generation = config['generation']
    if generation['chat_template'] is not False or generation['do_sample'] is not False or generation['stop_strings'] != ['###']:
        raise ValueError('Require completion-mode greedy language generation')
    if config['metric'] != dict(name='chrF++', word_order=2, scale='0-100') or set(config['models']) != set(LABELS):
        raise ValueError('Incompatible language metric/models metadata')
    indices = config['sample_indices']
    if len(indices) != 250 or any(integer(i, 'sample index') != i for i in indices) or indices != list(range(indices[0], indices[0] + 250)):
        raise ValueError('Require 250 contiguous final article indices')
    fields = ['model_label', 'model_identifier', 'n_articles', 'chrfpp', 'mean_prediction_word_count',
              'mean_reference_word_count', 'empty_prediction_rate']
    language = indexed_models(read_csv(language_dir / 'language_results.csv', fields), 'model_label')
    combined, articles, references = [], {}, None
    for label in LABELS:
        c, row = code[label], language[label]
        if integer(c['he_n'], 'code task count') != 164 or integer(row['n_articles'], 'article count') != 250:
            raise ValueError('Final evaluation requires 164 code tasks and 250 test articles per model')
        if 'model' in c and c['model'] != MODELS[label][0]:
            raise ValueError('Code display name differs from completion-mode MODELS entry')
        if row['model_identifier'] != config['models'][label]:
            raise ValueError('Language model identifier differs from metadata')
        saved = [json.loads(line) for line in (language_dir / f'{label}_articles.jsonl').read_text(encoding='utf-8').splitlines()]
        keyed = {}
        for item in saved:
            index = integer(item['sample_index'], 'article index')
            if index in keyed or not isinstance(item['reference_summary'], str) or item != article_record(
                    index, label, item['reference_summary'], item['raw_generated_summary']):
                raise ValueError('Duplicate/inconsistent article record')
            keyed[index] = item
        if set(keyed) != set(indices):
            raise ValueError('Missing/unexpected article indices')
        articles[label] = [keyed[i] for i in indices]
        refs = [r['reference_summary'] for r in articles[label]]
        if references is not None and refs != references:
            raise ValueError('References differ across models')
        references = refs
        lengths = dict(mean_prediction_word_count=statistics.mean(r['prediction_word_count'] for r in saved),
                       mean_reference_word_count=statistics.mean(r['reference_word_count'] for r in saved),
                       empty_prediction_rate=sum(not r['cleaned_generated_summary'] for r in saved) / 250)
        for field, expected in lengths.items():
            value = number(row[field], field, 0, 1 if field == 'empty_prediction_rate' else None)
            if not math.isclose(value, expected, rel_tol=0, abs_tol=1e-8):
                raise ValueError(f'{label}: article/CSV mismatch in {field}')
        combined.append(dict(model_label=label, role=NAMES[label], exploratory=label == 'M2n',
                             he_n=164, n_articles=250, pass_at_1=number(c['he_pass_at_1'], 'pass@1 (%)', 0, 100),
                             ser=number(c['he_syntax_error_pct'], 'SER (%)', 0, 100),
                             chrfpp=number(row['chrfpp'], 'chrF++ (0-100)', 0, 100), **lengths))
    for row, optimal in zip(combined, pareto_flags(combined)):
        row['pareto_optimal'] = optimal
    return combined, articles, config


def pareto_flags(rows):
    """Maximize pass@1 and chrF++; equality on both objectives is not dominance."""
    return [not any(other['pass_at_1'] >= row['pass_at_1'] and other['chrfpp'] >= row['chrfpp'] and
                    (other['pass_at_1'] > row['pass_at_1'] or other['chrfpp'] > row['chrfpp']) for other in rows) for row in rows]


def linguistic_bootstrap(rows, articles, resamples=1000, seed=0):
    """Paired article bootstrap: one shared index draw per replicate, corpus scores only."""
    labels = [r['model_label'] for r in rows]
    observed = {r['model_label']: r['chrfpp'] for r in rows}
    refs = [r['reference_summary'] for r in articles[labels[0]]]
    predictions = {label: [r['cleaned_generated_summary'] for r in articles[label]] for label in labels}
    for label in labels:
        if not math.isclose(eval_lib.chrfpp(predictions[label], refs), observed[label], rel_tol=0, abs_tol=1e-6):
            raise ValueError(f'{label}: saved chrF++ disagrees with article corpus/current metric')
    draws = {label: [] for label in labels}
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        indices = rng.integers(0, len(refs), len(refs))
        references = [refs[i] for i in indices]
        for label in labels:
            draws[label].append(eval_lib.chrfpp([predictions[label][i] for i in indices], references))
    scores, differences = [], []
    for label in labels:
        lo, hi = np.percentile(draws[label], [2.5, 97.5])
        scores.append(dict(model_label=label, corpus_chrfpp=observed[label], ci_low=float(lo), ci_high=float(hi), exploratory=label == 'M2n'))
    for a, b in PAIRS:
        lo, hi = np.percentile(np.array(draws[a]) - np.array(draws[b]), [2.5, 97.5])
        differences.append(dict(a=a, b=b, difference=observed[a] - observed[b], ci_low=float(lo), ci_high=float(hi), exploratory='M2n' in (a, b)))
    return scores, differences


def compare(args):
    """Write held-out comparison/Pareto plots and optional supplementary bootstrap CIs."""
    rows, articles, config = final_comparison(args.code_results, args.language_dir)
    bootstrap = linguistic_bootstrap(rows, articles, args.resamples, args.seed) if args.bootstrap else None
    pyplot()
    output = new_output(args.output_dir, dict(analysis='empirical 2D Pareto; supplementary linguistic bootstrap',
                        code_source=str(args.code_results), language_source=str(args.language_dir), language_config=config,
                        code_mode='completion (source CSV has no decoding provenance metadata)',
                        bootstrap=dict(enabled=args.bootstrap, seed=args.seed, resamples=args.resamples if args.bootstrap else None,
                                       interval='paired percentile 95%', units='chrF++ points'),
                        units=dict(pass_at_1='%', ser='%', chrfpp='0-100', empty_prediction_rate='0-1'), interpretation=__doc__))
    write_csv(output / 'model_comparison.csv', rows)
    plot_comparison(rows, output)
    if bootstrap:
        write_csv(output / 'language_bootstrap_scores.csv', bootstrap[0])
        write_csv(output / 'language_bootstrap_differences.csv', bootstrap[1])


def plot_convergence(label, stats, output):
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for field, title, style in [('generation_best', 'Generation best', '-o'),
                                ('generation_mean', 'Generation mean', '--'), ('best_so_far', 'Best so far (includes gen 0)', '-')]:
        ax.plot([r['generation'] for r in stats], [r[field] for r in stats], style,
                color=COLORS[label], alpha=.5 if field == 'generation_mean' else 1, label=title)
    n = 15 if label == 'M2' else 50
    ax.set(xlabel='Generation (0 = uniform reference)', ylabel='Validation fitness F (percentage-point scale)',
           title=f'{NAMES[label]}: {n}+{n} validation')
    ax.legend(fontsize=8)
    save_plot(fig, output / f'{label}_convergence.png')


def plot_comparison(rows, output):
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(9, 5))
    occupied = {}
    for row in rows:
        label = row['model_label']
        marker = 's' if label in ('B1', 'B2') else ('D' if label == 'M1' else ('*' if label == 'M2' else '^'))
        ax.scatter(row['pass_at_1'], row['chrfpp'], color=COLORS[label], marker=marker, s=100, label=NAMES[label])
        point = row['pass_at_1'], row['chrfpp']
        offset = occupied.get(point, 0)
        occupied[point] = offset + 1
        ax.annotate(label, point, xytext=(5, 6 + 12 * offset), textcoords='offset points')
    frontier = sorted(set((r['pass_at_1'], r['chrfpp']) for r in rows if r['pareto_optimal']))
    ax.plot([p[0] for p in frontier], [p[1] for p in frontier], '--', color='gray', label='Empirical frontier')
    ax.set(xlabel='HumanEvalPlus-TR pass@1 (%)', ylabel='MLSUM-TR corpus chrF++ (0–100)', title='Held-out performance: empirical Pareto frontier')
    ax.margins(x=.15, y=.15)
    ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1))
    save_plot(fig, output / 'pareto.png')
    bar_plot(rows, 'chrfpp', 'MLSUM-TR corpus chrF++ (0–100)', 'Final test summaries (250 aligned articles)', output / 'language_comparison.png')


def profile_run(directory, command):
    """Validate one completed Part 3 run and return its rows/metadata."""
    directory = Path(directory)
    meta = read_json(directory / 'metadata.json')
    settings = meta['settings']
    allowed = LABELS if command == 'generation' else tuple(MERGE_RECIPES)
    labels = settings['models']
    if meta['status'] != 'completed' or settings['command'] != command or not labels or len(set(labels)) != len(labels) or not set(labels) <= set(allowed):
        raise ValueError(f'{directory}: incomplete/incompatible profiling run')
    required = (['model_label', 'model_identifier', 'n_samples', 'batch_size', 'dtype', 'generated_tokens',
                 'generation_seconds', 'tokens_per_second', 'peak_allocated_bytes', 'peak_reserved_bytes',
                 'peak_allocated_mb', 'peak_reserved_mb', 'gpu_name'] if command == 'generation' else
                ['model_label', 'merge_method', 'recipe_path', 'merging_seconds'])
    rows = indexed_models(read_csv(directory / f'{command}_profile.csv', required), 'model_label', labels)
    if not meta['runtime']['gpu']:
        raise ValueError('Profiling GPU name is missing')
    if set(meta['model_identifiers']) != set(labels):
        raise ValueError('Incomplete profiling model identifier metadata')
    if command == 'generation':
        n = integer(settings['n'], 'profiling samples', 1)
        start = integer(settings['start'], 'profiling start')
        if (meta['dataset'], meta['split']) != ('gullnihal/mlsum_tr', 'validation') or meta['sample_indices'] != list(range(start, start + n)):
            raise ValueError('Invalid profiling dataset subset')
        if meta['memory_unit'] != 'bytes' or meta['memory_mb_unit'] != 'decimal MB' or meta['bytes_per_mb'] != 1_000_000:
            raise ValueError('Expected bytes and decimal MB, not MiB')
        if settings['batch_size'] != 1 or meta['generation']['batch_size'] != 1 or meta['generation']['max_new_tokens'] != settings['max_new_tokens']:
            raise ValueError('Invalid profiling generation settings')
        expected = dict(do_sample=False, temperature=None, top_p=None, top_k=None,
                        repetition_penalty=1.0, eos_token_ids=[151645, 151643], stop_strings=['###'],
                        num_beams=1, num_return_sequences=1, warmup_samples=1,
                        article_char_limit=1500, one_shot=eval_lib.SHOT_SUM)
        if any(key not in meta['generation'] or meta['generation'][key] != value for key, value in expected.items()):
            raise ValueError('Incomplete/incompatible generation protocol metadata')
        maximum = integer(settings['max_new_tokens'], 'max_new_tokens', 1)
        if not re.fullmatch('[0-9a-f]{64}', meta['prompts_sha256']):
            raise ValueError('Missing profiling prompt fingerprint')
        for label, row in rows.items():
            if row['model_identifier'] != meta['model_identifiers'][label] or row['dtype'] != meta['dtype'] or row['gpu_name'] != meta['runtime']['gpu']:
                raise ValueError('Profiling CSV/metadata model, GPU or precision mismatch')
            if integer(row['n_samples'], 'n_samples', 1) != n or integer(row['batch_size'], 'batch_size', 1) != 1:
                raise ValueError('Profiling CSV sample count/batch mismatch')
            tokens = integer(row['generated_tokens'], 'generated tokens')
            if tokens > n * maximum:
                raise ValueError('Generated token count exceeds configured maximum')
            seconds = number(row['generation_seconds'], 'generation seconds', 0)
            if seconds <= 0 or not math.isclose(number(row['tokens_per_second'], 'tokens/sec', 0), tokens / seconds, rel_tol=1e-8):
                raise ValueError('Invalid generation throughput')
            for kind in ('allocated', 'reserved'):
                byte_count = integer(row[f'peak_{kind}_bytes'], 'memory bytes')
                mb = number(row[f'peak_{kind}_mb'], 'decimal MB', 0)
                if not math.isclose(mb, byte_count / 1_000_000, rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError('Memory byte/decimal MB mismatch')
                row[f'peak_{kind}_mb'] = mb
            if row['peak_reserved_mb'] < row['peak_allocated_mb']:
                raise ValueError('Reserved GPU memory is smaller than allocated memory')
            row['tokens_per_second'] = float(row['tokens_per_second'])
    else:
        if meta['merge_flags'] != MERGE_FLAGS or any(meta['offline_environment'][key] != '1' for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')):
            raise ValueError('Incompatible merge flags/offline settings')
        if set(meta['recipes']) != set(labels):
            raise ValueError('Missing merge recipe metadata')
        for label, row in rows.items():
            recipe = meta['recipes'][label]
            if row['merge_method'] != MERGE_RECIPES[label][0] or row['recipe_path'] != recipe['recipe'] or Path(row['recipe_path']).name != Path(MERGE_RECIPES[label][1]).name:
                raise ValueError('Merge recipe/CSV mismatch')
            if recipe['method'] != row['merge_method'] or not recipe['parents'] or not re.fullmatch('[0-9a-f]{64}', recipe['recipe_sha256']):
                raise ValueError('Incomplete merge recipe metadata')
            if recipe['dtype'] != 'bfloat16':
                raise ValueError('Existing MergeKit recipes require bfloat16')
            row['merging_seconds'] = number(row['merging_seconds'], 'final construction seconds', 0)
            if row['merging_seconds'] <= 0:
                raise ValueError('Final construction time must be positive')
    return rows, meta


def summarize_runs(directories, command):
    """Aggregate comparable distinct run directories; missing SD stays unavailable."""
    if len({Path(d).resolve() for d in directories}) != len(directories):
        raise ValueError('Duplicate profiling directory is not an independent run')
    by_model, reference, identities, executions = {}, None, {}, set()
    for directory in directories:
        rows, meta = profile_run(directory, command)
        runtime = meta['runtime']
        timestamp = runtime['utc']
        if not isinstance(timestamp, str) or not timestamp or timestamp in executions:
            raise ValueError('Missing/duplicate runtime timestamp: copied records are not independent runs')
        executions.add(timestamp)
        signature = dict(gpu=runtime['gpu'], cuda=runtime['cuda_version'], packages=runtime['packages'],
                         device=meta['device'], scope=meta['scope'], environment=meta.get('environment', {}))
        if command == 'generation':
            signature.update({key: meta[key] for key in ('dtype', 'dataset', 'split', 'sample_indices', 'prompts_sha256', 'generation')})
        else:
            signature.update(flags=meta['merge_flags'], offline=meta['offline_environment'])
        if reference is not None and signature != reference:
            raise ValueError(f'{directory}: incompatible GPU, precision, subset or profiling settings')
        reference = signature
        for label, row in rows.items():
            identity = meta['model_identifiers'][label] if command == 'generation' else {
                key: meta['recipes'][label][key] for key in ('method', 'recipe_sha256', 'dtype', 'parents')}
            if label in identities and identity != identities[label]:
                raise ValueError(f'{label}: incompatible model identifier or merge recipe settings')
            identities[label] = identity
            by_model.setdefault(label, []).append(row)
    expected = LABELS if command == 'generation' else tuple(MERGE_RECIPES)
    if set(by_model) != set(expected):
        raise ValueError(f'Incomplete profiling model coverage: require {list(expected)}')
    fields = ['peak_allocated_mb', 'peak_reserved_mb', 'tokens_per_second'] if command == 'generation' else ['merging_seconds']
    summaries = {}
    for label, rows in by_model.items():
        summary = dict(n_runs=len(rows))
        for field in fields:
            values = [row[field] for row in rows]
            summary[field + '_mean'] = statistics.mean(values)
            summary[field + '_sd'] = statistics.stdev(values) if len(values) > 1 else None
        summaries[label] = summary
    return summaries, reference


def efficiency(args):
    """Summarize repeated hardware runs separately from historical optimization durations."""
    generation, gen_config = summarize_runs(args.generation_dirs, 'generation')
    merging, merge_config = summarize_runs(args.merge_dirs, 'merge')
    if gen_config['gpu'] != merge_config['gpu']:
        raise ValueError('Generation and construction runs must use the same GPU type')
    rows = []
    for label in LABELS:
        construction = merging.get(label, dict(n_runs=0, merging_seconds_mean=None, merging_seconds_sd=None))
        rows.append(dict(model_label=label, exploratory=label == 'M2n', generation_n_runs=generation[label]['n_runs'],
                         **{k: v for k, v in generation[label].items() if k != 'n_runs'},
                         construction_applicable=label in MERGE_RECIPES, construction_n_runs=construction['n_runs'],
                         **{k: v for k, v in construction.items() if k != 'n_runs'}))
    pyplot()
    output = new_output(args.output_dir, dict(analysis='supplementary hardware efficiency',
                        generation_sources=[str(p) for p in args.generation_dirs], merge_sources=[str(p) for p in args.merge_dirs],
                        generation_settings=gen_config, merge_settings=merge_config,
                        standard_deviation='sample SD (ddof=1); unavailable for one run',
                        independence='distinct directories and runtime timestamps; actual independent execution is assumed',
                        construction='final MergeKit invocation only; excludes CMA-ES search'))
    write_csv(output / 'efficiency_summary.csv', rows)
    plot_efficiency(rows, gen_config['gpu'], output)


def plot_efficiency(rows, gpu, output):
    for field, ylabel, title, subset in [
        ('peak_allocated_mb', 'Peak allocated memory (decimal MB)', 'GPU memory including resident weights', rows),
        ('peak_reserved_mb', 'Peak reserved memory (decimal MB)', 'Supplementary allocator memory', rows),
        ('tokens_per_second', 'Newly generated tokens / second', 'Generation throughput', rows),
        ('merging_seconds', 'Final checkpoint construction (seconds)', 'MergeKit construction; excludes CMA-ES', [r for r in rows if r['construction_applicable']])]:
        bar_plot(subset, field + '_mean', ylabel, f'{title}: {gpu}', output / f'{field}.png', field + '_sd')


def figures(args):
    """Redraw saved CSV results only: no article access, metric resampling, models or CUDA.

The input CSVs are precomputed evidence. This does not revalidate the omitted
article alignment or recompute corpus/bootstrap statistics.
"""
    import hashlib
    import shutil
    source = args.recorded_dir / 'analysis'
    convergence_dir = source / 'convergence_01'
    comparison_dir = source / 'comparison_bootstrap_01'
    efficiency_dir = source / 'efficiency_01'
    stats = {}
    for label in ('M2', 'M2n'):
        rows = read_csv(convergence_dir / f'{label}_convergence.csv', ['generation', 'n_candidates', 'generation_best', 'generation_mean', 'best_so_far'])
        for row in rows:
            for key in row:
                row[key] = number(row[key], key)
        if [r['generation'] for r in rows] != list(range(11)) or [r['n_candidates'] for r in rows] != [1] + [8] * 10:
            raise ValueError('Incomplete saved convergence statistics')
        stats[label] = rows
    comparison = indexed_models(read_csv(comparison_dir / 'model_comparison.csv', ['model_label', 'he_n', 'n_articles', 'pass_at_1', 'chrfpp', 'pareto_optimal']), 'model_label')
    comparison = [comparison[label] for label in LABELS]
    for row in comparison:
        if integer(row['he_n'], 'tasks') != 164 or integer(row['n_articles'], 'articles') != 250:
            raise ValueError('Saved comparison must contain final 164/250 results')
        for field in ('pass_at_1', 'chrfpp', 'ser'):
            row[field] = number(row[field], field, 0, 100)
        if row['pareto_optimal'] not in ('True', 'False'):
            raise ValueError('Invalid saved Pareto flag')
    if [r['pareto_optimal'] == 'True' for r in comparison] != pareto_flags(comparison):
        raise ValueError('Saved Pareto flags disagree with objectives')
    for row in comparison:
        row['pareto_optimal'] = row['pareto_optimal'] == 'True'
    efficiency_meta = read_json(efficiency_dir / 'metadata.json')
    hardware = indexed_models(read_csv(efficiency_dir / 'efficiency_summary.csv', ['model_label', 'construction_applicable']), 'model_label')
    hardware = [hardware[label] for label in LABELS]
    for row in hardware:
        if row['construction_applicable'] not in ('True', 'False'):
            raise ValueError('Invalid saved construction applicability')
        row['construction_applicable'] = row['construction_applicable'] == 'True'
        if row['construction_applicable'] != (row['model_label'] in MERGE_RECIPES):
            raise ValueError('Parents must have no construction latency')
        for field in ('peak_allocated_mb', 'peak_reserved_mb', 'tokens_per_second', 'merging_seconds'):
            for suffix in ('mean', 'sd'):
                key = field + '_' + suffix
                row[key] = number(row[key], key, 0) if row[key] else None
            if field != 'merging_seconds' and row[field + '_mean'] is None:
                raise ValueError('Missing hardware mean')
        if not row['construction_applicable'] and row['merging_seconds_mean'] is not None:
            raise ValueError('Parent construction latency must be unavailable')
        if row['construction_applicable'] and row['merging_seconds_mean'] is None:
            raise ValueError('Missing final construction latency')
    pyplot()
    files = [p for directory in (convergence_dir, comparison_dir, efficiency_dir) for p in directory.glob('*.csv')]
    hashes = {str(p.relative_to(args.recorded_dir)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    source_metadata = {str(p.relative_to(args.recorded_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in source.glob('*/metadata.json')}
    output = new_output(args.output_dir, dict(mode='saved CSV figure redraw', source=str(args.recorded_dir),
                        source_csv_sha256=hashes, source_metadata_sha256=source_metadata, raw_jsonl_required=False,
                        limitation='Does not recompute corpus chrF++ or bootstrap; does not verify article alignment.'))
    for directory in (convergence_dir, comparison_dir, efficiency_dir):
        target = output / directory.name
        target.mkdir()
        for file in directory.glob('*.csv'):
            shutil.copyfile(file, target / file.name)
    for label in ('M2', 'M2n'):
        plot_convergence(label, stats[label], output / convergence_dir.name)
    plot_comparison(comparison, output / comparison_dir.name)
    plot_efficiency(hardware, efficiency_meta['generation_settings']['gpu'], output / efficiency_dir.name)


def parse_args(argv=None):
    """Expose three independent analyses with explicit input directories and safe outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('convergence', 'compare', 'efficiency', 'figures'):
        sub = commands.add_parser(name)
        sub.add_argument('--output-dir', type=Path, default=RESULTS / 'analysis' / name)
        if name == 'convergence':
            sub.add_argument('--results-dir', type=Path, default=RESULTS)
            sub.add_argument('--logs-dir', type=Path, default=LOGS)
        elif name == 'compare':
            sub.add_argument('--code-results', type=Path, default=RESULTS / 'code_results.csv')
            sub.add_argument('--language-dir', type=Path, required=True, help='Part 2 final directory, containing metadata/CSV/JSONL')
            sub.add_argument('--bootstrap', action='store_true')
            sub.add_argument('--resamples', type=int, default=1000)
            sub.add_argument('--seed', type=int, default=0)
        elif name == 'efficiency':
            sub.add_argument('--generation-dirs', type=Path, nargs='+', required=True)
            sub.add_argument('--merge-dirs', type=Path, nargs='+', required=True)
        else:
            sub.add_argument('--recorded-dir', type=Path, required=True, help='recorded run containing analysis CSVs; no JSONL needed')
    args = parser.parse_args(argv)
    if args.command == 'compare' and (args.resamples < 2 or args.seed < 0):
        parser.error('resamples must be >= 2 and seed nonnegative')
    return args


def main(argv=None):
    """Run local analysis only; surface invalid/missing future inputs without substitutes."""
    args = parse_args(argv)
    try:
        {'convergence': convergence, 'compare': compare, 'efficiency': efficiency, 'figures': figures}[args.command](args)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        print(f'Analysis failed: {error}', file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
