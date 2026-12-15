"""Offline tests: synthetic articles and mocked generation; no downloads or GPUs."""
import csv
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_language as language


@pytest.fixture
def offline(monkeypatch, tmp_path):
    items = [dict(prompt=f'Haber {i}\nÖzet:', reference=f'başlık {i}') for i in range(5)]
    dataset = Mock(side_effect=lambda split, n, start=0: items[start:start + n])
    monkeypatch.setattr(language.eval_lib, 'mlsum', dataset)
    metric = Mock(return_value=42.5)
    monkeypatch.setattr(language.eval_lib, 'chrfpp', metric)
    cuda = SimpleNamespace(is_available=lambda: False, empty_cache=Mock())
    gen = SimpleNamespace(
        REPETITION_PENALTY=1.0, EOS_TOKEN_IDS=[151645, 151643],
        default_dtype=lambda: 'torch.bfloat16',
        torch=SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda=None)),
        load=Mock(side_effect=lambda path: (object(), object())),
        generate=Mock(side_effect=lambda tok, model, prompts, **kw: [f'  {p.splitlines()[0]}  ###ek' for p in prompts]),
    )
    monkeypatch.setitem(sys.modules, 'gen_utils', gen)
    # All labels remain selected through common.MODELS; remote-like mock IDs need no files.
    monkeypatch.setattr(language, 'MODELS', {label: (name, f'mock/{label}')
                                           for label, (name, _) in language.MODELS.items()})
    args = language.parse_args(['--models', 'B1', '--n', '3', '--start', '1',
                                '--batch-size', '2', '--output-dir', str(tmp_path)])
    return SimpleNamespace(args=args, gen=gen, dataset=dataset, metric=metric,
                           directory=tmp_path / 'final', items=items)


def test_defaults_and_model_selection():
    args = language.parse_args([])
    assert args.models == ['B1', 'B2', 'M1', 'M2', 'M2n']
    assert (args.n, args.start, args.batch_size, args.max_new_tokens) == (250, 0, 20, 80)
    assert language.parse_args(['--models', ' M2n,B2 ']).models == ['M2n', 'B2']


@pytest.mark.parametrize('argv', [
    ['--models', 'unknown'], ['--models', ''], ['--models', 'B1,B1'], ['--models', 'B1,'],
    ['--n', '0'], ['--n', '-1'], ['--start', '-1'], ['--batch-size', '0'],
    ['--max-new-tokens', '-1'], ['--n', 'abc'], ['--experiment', 'validation'],
])
def test_invalid_arguments(argv):
    with pytest.raises(SystemExit) as error:
        language.parse_args(argv)
    assert error.value.code == 2


def test_alignment_cleaning_corpus_metric_and_serialization(offline):
    f = offline
    f.gen.generate.side_effect = [['  İlk  özet\n### artık', '###boş'], ['Son\nÖrnek: ek']]
    result = language.evaluate(f.args)[0]
    f.dataset.assert_called_once_with('test', 3, start=1)
    calls = f.gen.generate.call_args_list
    assert calls[0].args[2] == [f.items[1]['prompt'], f.items[2]['prompt']]
    assert calls[1].args[2] == [f.items[3]['prompt']]
    assert calls[0].kwargs == dict(max_new_tokens=80, bs=2, stop_strings=['###'], desc='B1:mlsum-test')
    # One metric call over the complete corpus, including the empty prediction.
    f.metric.assert_called_once_with(['İlk özet', '', 'Son'], ['başlık 1', 'başlık 2', 'başlık 3'])
    assert result['chrfpp'] == 42.5
    assert result['mean_prediction_word_count'] == 1
    assert result['mean_reference_word_count'] == 2
    assert result['empty_prediction_rate'] == pytest.approx(1 / 3)
    rows = [json.loads(line) for line in (f.directory / 'B1_articles.jsonl').read_text().splitlines()]
    assert [r['sample_index'] for r in rows] == [1, 2, 3]
    assert [r['reference_summary'] for r in rows] == ['başlık 1', 'başlık 2', 'başlık 3']
    assert rows[0]['raw_generated_summary'] == '  İlk  özet\n### artık'
    assert rows[1]['prediction_word_count'] == 0
    assert all(r['model_label'] == 'B1' for r in rows)
    with (f.directory / 'language_results.csv').open() as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 1
    assert csv_rows[0]['model_identifier'] == 'mock/B1'
    assert float(csv_rows[0]['chrfpp']) == 42.5
    meta = json.loads((f.directory / 'metadata.json').read_text())
    assert meta['config']['sample_indices'] == [1, 2, 3]
    assert meta['config']['dataset'] == 'gullnihal/mlsum_tr'
    assert meta['config']['split'] == 'test'
    assert meta['config']['dtype'] == 'torch.bfloat16'
    assert meta['config']['generation']['article_char_limit'] == 1500
    assert meta['runtime_sessions'][0]['python']


def test_existing_mlsum_prompt_and_truncation(monkeypatch):
    # Exercise the existing helper through a fake datasets module, without networking.
    class FakeDataset:
        def select(self, indices):
            assert list(indices) == [7, 8]
            return [dict(text='x' * 1600, summary=f'ref {i}') for i in indices]

    loader = Mock(return_value=FakeDataset())
    monkeypatch.setitem(sys.modules, 'datasets', SimpleNamespace(load_dataset=loader))
    args = language.parse_args(['--n', '2', '--start', '7'])
    items = language.load_items(args)
    loader.assert_called_once_with('gullnihal/mlsum_tr', split='test')
    assert items[0]['prompt'] == language.eval_lib.SHOT_SUM + 'Haber: ' + 'x' * 1500 + '\nÖzet:'
    assert [i['reference'] for i in items] == ['ref 7', 'ref 8']


@pytest.mark.parametrize('problem', ['bounds', 'count', 'fields'])
def test_invalid_dataset_subset(offline, problem):
    f = offline
    f.dataset.side_effect = IndexError('out of range') if problem == 'bounds' else None
    f.dataset.return_value = [] if problem == 'count' else [dict(prompt='x', reference=None)] * f.args.n
    with pytest.raises(ValueError):
        language.evaluate(f.args)
    f.gen.load.assert_not_called()
    assert not f.directory.exists()


def test_resume_after_interruption_and_completed_resume(offline):
    f = offline
    f.gen.generate.side_effect = [['ilk', ''], RuntimeError('disconnect')]
    with pytest.raises(RuntimeError, match='disconnect'):
        language.evaluate(f.args)
    assert len((f.directory / 'B1_articles.jsonl').read_text().splitlines()) == 2
    assert not (f.directory / 'language_results.csv').exists()
    f.gen.torch.cuda.empty_cache.assert_called_once()
    f.args.resume = True
    f.gen.generate.reset_mock(side_effect=True)
    f.gen.generate.return_value = ['son']
    language.evaluate(f.args)
    f.gen.generate.assert_called_once()
    assert f.gen.generate.call_args.args[2] == [f.items[3]['prompt']]
    f.metric.assert_called_once_with(['ilk', '', 'son'], ['başlık 1', 'başlık 2', 'başlık 3'])
    f.gen.load.reset_mock()
    f.gen.generate.reset_mock()
    language.evaluate(f.args)
    f.gen.load.assert_not_called()
    f.gen.generate.assert_not_called()
    rows = [json.loads(line) for line in (f.directory / 'B1_articles.jsonl').read_text().splitlines()]
    assert [r['sample_index'] for r in rows] == [1, 2, 3]
    with (f.directory / 'language_results.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 1


@pytest.mark.parametrize('change', ['models', 'n', 'start', 'batch_size', 'max_new_tokens', 'dtype', 'identifier', 'subset'])
def test_incompatible_resume_rejected(offline, change):
    f = offline
    language.evaluate(f.args)
    f.args.resume = True
    if change == 'models':
        f.args.models = ['B2']
    elif change == 'dtype':
        f.gen.default_dtype = lambda: 'torch.float16'
    elif change == 'identifier':
        language.MODELS['B1'] = ('B1', 'mock/changed')
    elif change == 'subset':
        f.items[1]['prompt'] += 'changed'
    else:
        setattr(f.args, change, getattr(f.args, change) + 1)
    f.gen.load.reset_mock()
    with pytest.raises(ValueError, match='Incompatible checkpoint'):
        language.evaluate(f.args)
    f.gen.load.assert_not_called()


@pytest.mark.parametrize('damage', ['duplicate', 'gap', 'reference', 'label', 'cleaned', 'count', 'truncated', 'partial_batch'])
def test_bad_article_checkpoints_rejected(offline, damage):
    f = offline
    language.evaluate(f.args)
    path = f.directory / 'B1_articles.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if damage == 'duplicate':
        rows[1] = rows[0]
    elif damage == 'gap':
        del rows[0]
    elif damage == 'reference':
        rows[0]['reference_summary'] = 'wrong'
    elif damage == 'label':
        rows[0]['model_label'] = 'B2'
    elif damage == 'cleaned':
        rows[0]['cleaned_generated_summary'] = 'wrong'
    elif damage == 'count':
        rows[0]['prediction_word_count'] = 99
    elif damage == 'partial_batch':
        rows = rows[:1]
    text = ''.join(json.dumps(row) + '\n' for row in rows)
    path.write_text(text + ('{"sample_index":' if damage == 'truncated' else ''))
    f.args.resume = True
    f.gen.load.reset_mock()
    with pytest.raises(ValueError, match='Invalid checkpoint'):
        language.evaluate(f.args)
    f.gen.load.assert_not_called()


def test_no_overwrite_and_pilot_separation(offline):
    f = offline
    language.evaluate(f.args)
    original = (f.directory / 'B1_articles.jsonl').read_bytes()
    with pytest.raises(FileExistsError, match='already contains'):
        language.evaluate(f.args)
    f.args.experiment = 'pilot'
    language.evaluate(f.args)
    assert (f.args.output_dir / 'pilot' / 'language_results.csv').exists()
    assert (f.directory / 'B1_articles.jsonl').read_bytes() == original


def test_orphan_directory_and_missing_resume(offline):
    f = offline
    f.args.resume = True
    with pytest.raises(FileNotFoundError, match='Cannot resume'):
        language.evaluate(f.args)
    f.args.resume = False
    f.directory.mkdir()
    (f.directory / 'unrelated.csv').write_text('keep')
    with pytest.raises(FileExistsError, match='nonempty'):
        language.evaluate(f.args)
    assert (f.directory / 'unrelated.csv').read_text() == 'keep'


@pytest.mark.parametrize('predictions', [[], ['only one'], ['first', None]])
def test_invalid_generation_does_not_save_partial_batch(offline, predictions):
    f = offline
    f.gen.generate.side_effect = None
    f.gen.generate.return_value = predictions
    with pytest.raises(ValueError):
        language.evaluate(f.args)
    assert not (f.directory / 'B1_articles.jsonl').exists()


def test_missing_checkpoint_and_load_failure(offline):
    f = offline
    language.MODELS['B1'] = ('B1', str(f.args.output_dir / 'missing_model'))
    with pytest.raises(FileNotFoundError, match='Missing model checkpoint B1'):
        language.evaluate(f.args)
    f.gen.load.assert_not_called()
    f.args.resume = True
    model_dir = Path(language.MODELS['B1'][1])
    model_dir.mkdir()
    (model_dir / 'config.json').write_text('{}')
    (model_dir / 'model.safetensors').touch()
    f.gen.load.side_effect = OSError('missing tokenizer')
    with pytest.raises(RuntimeError, match='Cannot load model B1:.*missing tokenizer'):
        language.evaluate(f.args)


def test_one_model_at_a_time_and_cleanup(offline):
    f = offline
    f.args.models = list(language.MODELS)
    live = []
    class FakeModel:
        pass

    def load(path):
        gc.collect()
        assert all(ref() is None for ref in live)
        assert f.gen.torch.cuda.empty_cache.call_count == len(live)
        model = FakeModel()
        live.append(weakref.ref(model))
        return object(), model

    # Mocks retain call arguments, so use an ordinary function for generation.
    f.gen.load.side_effect = load
    f.gen.generate = lambda tok, model, prompts, **kw: [''] * len(prompts)
    results = language.evaluate(f.args)
    assert [r['model_label'] for r in results] == f.args.models
    assert [call.args[0] for call in f.gen.load.call_args_list] == [f'mock/{label}' for label in f.args.models]
    assert all(ref() is None for ref in live)
    assert f.gen.torch.cuda.empty_cache.call_count == 5
    assert all(r['empty_prediction_rate'] == 1 for r in results)


def test_atomic_write_failure_retains_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'checkpoint.jsonl'
    language.atomic_write(path, 'previous\n')
    monkeypatch.setattr(language.os, 'replace', Mock(side_effect=OSError('disconnect')))
    with pytest.raises(OSError):
        language.atomic_write(path, 'new\n')
    assert path.read_text() == 'previous\n'


def test_real_corpus_metric_when_available():
    pytest.importorskip('sacrebleu')
    rows = [language.article_record(0, 'B1', 'bir iki üç', 'bir iki'),
            language.article_record(1, 'B1', 'dört beş altı yedi', '')]
    from sacrebleu.metrics import CHRF
    expected = CHRF(word_order=2).corpus_score(['bir iki', ''], [['bir iki üç', 'dört beş altı yedi']]).score
    assert language.score_model('B1', rows)['chrfpp'] == pytest.approx(expected)
