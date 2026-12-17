"""Offline scientific analysis tests; all analysis outputs use synthetic temporary inputs."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import analyze_language as analysis


def dump_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def write_search(path, generations=2, population=2):
    rows = []
    for gen in range(generations + 1):
        for idx in ([-1] if gen == 0 else range(population)):
            # Gen 1 candidates are worse than the uniform reference; later generations improve.
            score = 40 if gen == 0 else 30 + gen * 3 + idx
            rows.append(dict(gen=gen, idx=idx, fitness=score, pass1_val=score,
                             chrf_val=score, ser_val=0, w=json.dumps([.5] * 6)))
    analysis.write_csv(path, rows)
    return rows


def test_generation_zero_mean_best_and_cumulative(tmp_path):
    path = tmp_path / 'search.csv'
    write_search(path, generations=3)
    stats, best, _ = analysis.search_statistics(path, generations=3, population=2)
    assert stats[0] == dict(generation=0, n_candidates=1, generation_best=40, generation_mean=40, best_so_far=40)
    assert stats[1]['generation_best'] == 34 and stats[1]['generation_mean'] == 33.5
    assert [row['best_so_far'] for row in stats] == [40, 40, 40, 40]
    assert (best['gen'], best['idx']) == (0, -1)  # Earliest candidate wins a tie.


@pytest.mark.parametrize('damage', ['formula', 'duplicate', 'missing', 'population', 'uniform', 'nan', 'scale'])
def test_invalid_search_records(tmp_path, damage):
    path = tmp_path / 'search.csv'
    rows = write_search(path)
    if damage == 'formula':
        rows[1]['fitness'] += 1
    elif damage == 'duplicate':
        rows.append(rows[1])
    elif damage == 'missing':
        rows.pop()
    elif damage == 'population':
        rows[-1]['idx'] = 2
    elif damage == 'uniform':
        rows[0]['w'] = json.dumps([.3] * 6)
    elif damage == 'nan':
        rows[1]['fitness'] = 'nan'
    else:
        rows[1]['chrf_val'] = 101
    analysis.write_csv(path, rows)
    with pytest.raises(ValueError):
        analysis.search_statistics(path, generations=2, population=2)


@pytest.mark.parametrize('text', ['== gen 1 done in 3s\n',
    '== gen 1 done in 3s\n== gen 1 done in 4s\n== gen 2 done in 2s',
    '== gen 1 done in nans\n== gen 2 done in 2s'])
def test_duration_rejects_missing_duplicate_nonfinite(tmp_path, text):
    path = tmp_path / 'search.log'
    path.write_text(text)
    with pytest.raises(ValueError):
        analysis.search_durations(path, generations=2)


def test_duration_extraction(tmp_path):
    path = tmp_path / 'search.log'
    path.write_text('warm-up 999s\n== gen 2 done in 5.5s  best-so-far F=41\n== gen 1 done in 3s\n')
    assert analysis.search_durations(path, generations=2) == {1: 3, 2: 5.5}


def test_pareto_dominance_tradeoff_and_exact_ties():
    rows = [dict(pass_at_1=a, chrfpp=b) for a, b in [(5, 5), (5, 5), (6, 4), (4, 4), (5, 3)]]
    assert analysis.pareto_flags(rows) == [True, True, True, False, False]


@pytest.fixture
def final_inputs(tmp_path):
    language = tmp_path / 'final'
    language.mkdir()
    config = dict(experiment='final', dataset='gullnihal/mlsum_tr', split='test',
                  sample_indices=list(range(250)), models={label: f'mock/{label}' for label in analysis.LABELS},
                  generation=dict(chat_template=False, do_sample=False, stop_strings=['###']),
                  metric=dict(name='chrF++', word_order=2, scale='0-100'))
    dump_json(language / 'metadata.json', dict(config=config))
    code, scores, articles = [], [], {}
    for i, label in enumerate(analysis.LABELS):
        code.append(dict(label=label, he_n=164, he_pass_at_1=40 + i, he_syntax_error_pct=2))
        saved = [analysis.article_record(j, label, f'ref {j}', '' if j == 0 else f'{label} {j}') for j in range(250)]
        articles[label] = saved
        (language / f'{label}_articles.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in reversed(saved)))
        scores.append(dict(model_label=label, model_identifier=f'mock/{label}', n_articles=250,
                           chrfpp=30 + i, mean_prediction_word_count=498 / 250,
                           mean_reference_word_count=2, empty_prediction_rate=1 / 250))
    code_path = tmp_path / 'code_results.csv'
    analysis.write_csv(code_path, list(reversed(code)))
    analysis.write_csv(language / 'language_results.csv', [scores[i] for i in [2, 0, 4, 1, 3]])
    return code_path, language, config, code, scores, articles


def test_final_model_alignment_and_preserved_scores(final_inputs):
    code, language, _, _, _, _ = final_inputs
    rows, articles, _ = analysis.final_comparison(code, language)
    assert [r['model_label'] for r in rows] == list(analysis.LABELS)
    assert [r['pass_at_1'] for r in rows] == [40, 41, 42, 43, 44]
    assert [r['chrfpp'] for r in rows] == [30, 31, 32, 33, 34]
    assert [r['pareto_optimal'] for r in rows] == [False] * 4 + [True]
    assert articles['B1'][0]['sample_index'] == 0 and articles['M2'][0]['cleaned_generated_summary'] == ''
    assert rows[-1]['exploratory'] and not rows[-2]['exploratory']


@pytest.mark.parametrize('damage', ['pilot', 'validation', 'chat', 'count', 'code_count', 'missing',
    'duplicate', 'nan', 'scale', 'reference', 'article_duplicate', 'length', 'identifier'])
def test_invalid_final_inputs(final_inputs, damage):
    code, language, config, code_rows, scores, articles = final_inputs
    if damage in ('pilot', 'validation', 'chat'):
        if damage == 'pilot':
            config['experiment'] = 'pilot'
        elif damage == 'validation':
            config['split'] = 'validation'
        else:
            config['generation']['chat_template'] = True
        dump_json(language / 'metadata.json', dict(config=config))
    elif damage == 'code_count':
        code_rows[0]['he_n'] = 163
        analysis.write_csv(code, code_rows)
    elif damage in ('reference', 'article_duplicate'):
        rows = articles['M2']
        if damage == 'reference':
            rows[1] = analysis.article_record(1, 'M2', 'wrong ref', 'M2 1')
        else:
            rows[1] = rows[0]
        (language / 'M2_articles.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    else:
        if damage == 'count':
            scores[0]['n_articles'] = 20
        elif damage == 'missing':
            scores.pop()
        elif damage == 'duplicate':
            scores.append(scores[0])
        elif damage == 'nan':
            scores[0]['chrfpp'] = 'nan'
        elif damage == 'scale':
            scores[0]['chrfpp'] = 101
        elif damage == 'length':
            scores[0]['mean_prediction_word_count'] = 999
        else:
            scores[0]['model_identifier'] = 'wrong'
        analysis.write_csv(language / 'language_results.csv', scores)
    with pytest.raises(ValueError):
        analysis.final_comparison(code, language)


def test_paired_bootstrap_alignment_empty_predictions_and_seed(final_inputs, monkeypatch):
    code, language, _, _, _, _ = final_inputs
    rows, articles, _ = analysis.final_comparison(code, language)
    calls = []

    def metric(predictions, references):
        assert len(predictions) == len(references) == 250
        for prediction, reference in zip(predictions, references):
            assert prediction == '' or prediction.split()[1] == reference.split()[1]
        calls.append((list(predictions), list(references)))
        label = next(p.split()[0] for p in predictions if p)
        return 10 + list(analysis.LABELS).index(label) + sum(int(r.split()[1]) for r in references) / 250

    monkeypatch.setattr(analysis.eval_lib, 'chrfpp', metric)
    for row in rows:
        label = row['model_label']
        row['chrfpp'] = metric([r['cleaned_generated_summary'] for r in articles[label]],
                               [r['reference_summary'] for r in articles[label]])
    calls.clear()
    first = analysis.linguistic_bootstrap(rows, articles, resamples=8, seed=42)
    assert calls[0][0][0] == ''  # Empty original predictions are retained.
    for offset in range(5, len(calls), 5):
        assert all(calls[offset][1] == calls[offset + i][1] for i in range(5))
    second = analysis.linguistic_bootstrap(rows, articles, resamples=8, seed=42)
    assert first == second
    for pair in first[1]:
        assert pair['ci_low'] == pytest.approx(pair['difference'])
        assert pair['ci_high'] == pytest.approx(pair['difference'])
        assert pair['exploratory'] == (pair['a'] == 'M2n')


def test_bootstrap_actual_corpus_metric():
    pytest.importorskip('sacrebleu')
    articles = {label: [analysis.article_record(i, label, 'bir iki üç', raw) for i, raw in enumerate(['bir iki', ''])]
                for label in analysis.LABELS}
    score = analysis.eval_lib.chrfpp(['bir iki', ''], ['bir iki üç', 'bir iki üç'])
    rows = [dict(model_label=label, chrfpp=score) for label in analysis.LABELS]
    scores, differences = analysis.linguistic_bootstrap(rows, articles, resamples=4)
    assert all(math_value == 0 for pair in differences for math_value in (pair['difference'], pair['ci_low'], pair['ci_high']))
    assert all(np.isfinite(row['ci_low']) for row in scores)


@pytest.fixture
def hardware_inputs(tmp_path):
    def make(command, name, value=1, order=None):
        path = tmp_path / name
        path.mkdir()
        labels = list(order or (analysis.LABELS if command == 'generation' else analysis.MERGE_RECIPES))
        meta = dict(status='completed', settings=dict(command=command, models=labels),
                    runtime=dict(utc=name, gpu='Mock L4', cuda_version='12', packages={'torch': 'mock'}),
                    device=0, scope='synthetic scope', model_identifiers={l: f'mock/{l}' for l in labels})
        if command == 'generation':
            meta['settings'].update(n=2, start=0, batch_size=1, max_new_tokens=80)
            meta.update(dtype='torch.bfloat16', dataset='gullnihal/mlsum_tr', split='validation',
                        sample_indices=[0, 1], prompts_sha256='a' * 64,
                        generation=dict(batch_size=1, max_new_tokens=80, do_sample=False,
                                        temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                        eos_token_ids=[151645, 151643], stop_strings=['###'],
                                        num_beams=1, num_return_sequences=1, warmup_samples=1,
                                        article_char_limit=1500, one_shot=analysis.eval_lib.SHOT_SUM),
                        memory_unit='bytes', memory_mb_unit='decimal MB', bytes_per_mb=1_000_000)
            rows = [dict(model_label=l, model_identifier=f'mock/{l}', n_samples=2, batch_size=1,
                         dtype='torch.bfloat16', generated_tokens=20 * value, generation_seconds=2,
                         tokens_per_second=10 * value, peak_allocated_bytes=1_000_000 * value,
                         peak_reserved_bytes=2_000_000 * value, peak_allocated_mb=value,
                         peak_reserved_mb=2 * value, gpu_name='Mock L4') for l in labels]
        else:
            meta.update(merge_flags=analysis.MERGE_FLAGS, offline_environment=dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'),
                        recipes={l: dict(method=analysis.MERGE_RECIPES[l][0], recipe=analysis.MERGE_RECIPES[l][1],
                                         recipe_sha256='b' * 64, dtype='bfloat16', parents={'parent': 'cached'}) for l in labels})
            rows = [dict(model_label=l, merge_method=meta['recipes'][l]['method'], recipe_path=meta['recipes'][l]['recipe'], merging_seconds=3 * value) for l in labels]
        dump_json(path / 'metadata.json', meta)
        analysis.write_csv(path / f'{command}_profile.csv', rows)
        return path
    return make


def test_hardware_mean_sample_sd_single_run_and_order(hardware_inputs):
    one = hardware_inputs('generation', 'gen1')
    two = hardware_inputs('generation', 'gen2', value=3, order=reversed(analysis.LABELS))
    single, _ = analysis.summarize_runs([one], 'generation')
    assert single['B1']['peak_allocated_mb_sd'] is None
    repeated, _ = analysis.summarize_runs([one, two], 'generation')
    assert repeated['B1']['n_runs'] == 2
    assert repeated['B1']['peak_allocated_mb_mean'] == 2
    assert repeated['B1']['peak_allocated_mb_sd'] == pytest.approx(np.sqrt(2))
    assert repeated['B1']['tokens_per_second_mean'] == 20
    merge_one = hardware_inputs('merge', 'merge1')
    merge_two = hardware_inputs('merge', 'merge2', value=3, order=reversed(analysis.MERGE_RECIPES))
    merging, _ = analysis.summarize_runs([merge_one, merge_two], 'merge')
    assert merging['M2']['merging_seconds_mean'] == 6
    assert merging['M2']['merging_seconds_sd'] == pytest.approx(np.sqrt(18))


@pytest.mark.parametrize('damage', ['gpu', 'dtype', 'generation', 'indices', 'mb', 'status', 'duplicate', 'missing'])
def test_invalid_profiling_runs(hardware_inputs, damage):
    one = hardware_inputs('generation', 'gen1')
    two = hardware_inputs('generation', 'gen2')
    meta = analysis.read_json(two / 'metadata.json')
    if damage == 'gpu':
        meta['runtime']['gpu'] = 'A4000'
    elif damage == 'dtype':
        meta['dtype'] = 'torch.float16'
    elif damage == 'generation':
        meta['generation']['do_sample'] = True
    elif damage == 'indices':
        meta['sample_indices'] = [1, 2]
    elif damage == 'status':
        meta['status'] = 'started'
    else:
        file = two / 'generation_profile.csv'
        rows = analysis.read_csv(file, ['model_label'])
        if damage == 'mb':
            rows[0]['peak_allocated_mb'] = 1_000_000 / 1_048_576
        elif damage == 'duplicate':
            rows.append(rows[0])
        else:
            rows.pop()
        analysis.write_csv(file, rows)
    dump_json(two / 'metadata.json', meta)
    with pytest.raises(ValueError):
        analysis.summarize_runs([one, two], 'generation')


def test_duplicate_directory_and_incompatible_merge_recipe(hardware_inputs):
    one = hardware_inputs('merge', 'merge1')
    with pytest.raises(ValueError, match='independent run'):
        analysis.summarize_runs([one, one], 'merge')
    two = hardware_inputs('merge', 'merge2')
    meta = analysis.read_json(two / 'metadata.json')
    meta['recipes']['M2']['recipe_sha256'] = 'c' * 64
    dump_json(two / 'metadata.json', meta)
    with pytest.raises(ValueError, match='recipe settings'):
        analysis.summarize_runs([one, two], 'merge')


def test_copied_profiling_records_are_not_independent(hardware_inputs):
    one = hardware_inputs('generation', 'gen1')
    two = hardware_inputs('generation', 'gen2')
    meta = analysis.read_json(two / 'metadata.json')
    meta['runtime']['utc'] = 'gen1'
    dump_json(two / 'metadata.json', meta)
    with pytest.raises(ValueError, match='not independent'):
        analysis.summarize_runs([one, two], 'generation')


def test_comparison_serialization_and_plots(final_inputs, tmp_path, monkeypatch):
    pytest.importorskip('matplotlib')
    code, language, *_ = final_inputs
    out = tmp_path / 'comparison'
    def metric(predictions, references):
        label = next(p.split()[0] for p in predictions if p)
        return 30 + list(analysis.LABELS).index(label)
    monkeypatch.setattr(analysis.eval_lib, 'chrfpp', metric)
    analysis.main(['compare', '--code-results', str(code), '--language-dir', str(language),
                   '--output-dir', str(out), '--bootstrap', '--resamples', '4'])
    assert len(analysis.read_csv(out / 'model_comparison.csv', ['pareto_optimal'])) == 5
    assert all((out / name).read_bytes().startswith(b'\x89PNG') for name in ('pareto.png', 'language_comparison.png'))
    assert len(analysis.read_csv(out / 'language_bootstrap_scores.csv', ['ci_low', 'ci_high'])) == 5
    assert len(analysis.read_csv(out / 'language_bootstrap_differences.csv', ['difference', 'exploratory'])) == 4
    with pytest.raises(SystemExit):
        analysis.main(['compare', '--code-results', str(code), '--language-dir', str(language), '--output-dir', str(out)])


def test_efficiency_output_and_baseline_construction_not_applicable(hardware_inputs, tmp_path):
    pytest.importorskip('matplotlib')
    gen = hardware_inputs('generation', 'gen')
    merge = hardware_inputs('merge', 'merge')
    out = tmp_path / 'efficiency'
    analysis.main(['efficiency', '--generation-dirs', str(gen), '--merge-dirs', str(merge), '--output-dir', str(out)])
    rows = analysis.read_csv(out / 'efficiency_summary.csv', ['model_label'])
    assert rows[0]['merging_seconds_mean'] == rows[1]['merging_seconds_mean'] == ''
    assert rows[0]['construction_applicable'] == 'False'
    assert rows[2]['merging_seconds_mean'] == '3.0' or rows[2]['merging_seconds_mean'] == '3'
    assert all(row['peak_allocated_mb_sd'] == '' for row in rows)
    assert len(list(out.glob('*.png'))) == 4


def test_convergence_output_without_future_results(tmp_path):
    pytest.importorskip('matplotlib')
    results, logs, out = [tmp_path / name for name in ('results', 'logs', 'analysis')]
    results.mkdir()
    logs.mkdir()
    for suffix in ('', '_n'):
        rows = write_search(results / f'evo_log{suffix}.csv', generations=10, population=8)
        (logs / f'evo_search{suffix}.log').write_text('\n'.join(f'== gen {g} done in {g}s' for g in range(1, 11)))
    dump_json(results / 'evo_best.json', dict(gen=10, idx=7, w=[.5] * 6, fitness=67, seed=0, gamma=.6, delta=.2, nval=15))
    best = dict(w=[.5] * 6, fresh_fitness=30, fresh_split=dict(mbpp=[50, 90], mlsum_val=[50, 90]), revalidation=[])
    for idx in (5, 6, 7):
        source = next(r for r in rows if r['gen'] == 10 and r['idx'] == idx)
        best['revalidation'].append(dict(gen=10, idx=idx, w=[.5] * 6, search_fitness=source['fitness'],
                                         fresh_fitness=30, fresh_pass1=30, fresh_chrf=30, fresh_ser=0))
    dump_json(results / 'evo_best_n.json', best)
    seeds = {l: dict(effective_seed=s, popsize=8, generations=10) for l, s in [('M2', 123), ('M2n', 456)]}
    dump_json(results / 'search_seeds.json', seeds)
    analysis.main(['convergence', '--results-dir', str(results), '--logs-dir', str(logs), '--output-dir', str(out)])
    assert len(list(out.glob('*.png'))) == 2
    assert [float(r['recorded_seconds']) for r in analysis.read_csv(out / 'search_cost.csv', ['recorded_seconds'])] == [55, 55]
    summary = analysis.read_csv(out / 'convergence_summary.csv', ['initial_fitness', 'absolute_improvement'])
    assert summary[0]['effective_seed'] == '123' and float(summary[0]['absolute_improvement']) == 27


@pytest.mark.parametrize('argv', [[], ['compare'], ['efficiency'],
    ['compare', '--language-dir', 'missing', '--resamples', '1'],
    ['compare', '--language-dir', 'missing', '--seed', '-1']])
def test_cli_validation(argv):
    with pytest.raises(SystemExit):
        analysis.parse_args(argv)
