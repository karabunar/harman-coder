"""Offline profiling tests: synthetic IDs, CUDA/timers/subprocesses are all mocked."""
from contextlib import nullcontext
import csv
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import profile_efficiency as profile


def checkpoint(path):
    path.mkdir(parents=True)
    (path / 'config.json').write_text('{}')
    (path / 'model.safetensors').write_bytes(b'synthetic weights')
    return path


@pytest.fixture
def offline(monkeypatch, tmp_path):
    events, references = [], []
    cuda = SimpleNamespace(
        is_available=lambda: True, get_device_name=lambda device: 'Mock L4',
        synchronize=Mock(side_effect=lambda device: events.append('sync')),
        reset_peak_memory_stats=Mock(side_effect=lambda device: events.append('reset')),
        max_memory_allocated=Mock(return_value=123456),
        max_memory_reserved=Mock(return_value=234567),
        empty_cache=Mock(side_effect=lambda: events.append('free')),
    )
    torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda='mock'), no_grad=nullcontext)
    counts = itertools.cycle([9, 2, 4])  # warm-up, measured sample 1, measured sample 2

    class Encoded(dict):
        def __init__(self):
            self.input_ids = SimpleNamespace(shape=(1, 3))
            super().__init__(input_ids=self.input_ids)

        def to(self, device):
            events.append('transfer')
            return self

    tokenizer = Mock(side_effect=lambda *a, **kw: (events.append('tokenize') or Encoded()))
    tokenizer.pad_token_id = 151643
    calls = []

    class Model:
        device, dtype = 'cuda:0', 'torch.bfloat16'

        def generate(self, **kwargs):
            events.append('generate')
            calls.append(kwargs)
            new_ids = [42] * (next(counts) - 1) + [151645]  # Include terminal EOS.
            sequence = [101, 102, 103] + new_ids
            return SimpleNamespace(shape=(1, len(sequence)))

    def load(path):
        assert all(ref() is None for ref in references), 'previous model is still resident'
        model = Model()
        references.append(weakref.ref(model))
        events.append('load')
        return tokenizer, model

    gen = SimpleNamespace(torch=torch, load=Mock(side_effect=load), default_dtype=lambda: 'torch.bfloat16',
                          REPETITION_PENALTY=1.0, EOS_TOKEN_IDS=[151645, 151643])
    monkeypatch.setitem(sys.modules, 'gen_utils', gen)
    monkeypatch.setattr(profile, 'require_cuda', lambda: torch)
    ticks = itertools.count()
    timer = Mock(side_effect=lambda: (events.append('timer') or float(next(ticks))))
    monkeypatch.setattr(profile, 'time', SimpleNamespace(perf_counter=timer))
    items = [dict(prompt='birinci istem', reference='a'), dict(prompt='ikinci istem', reference='b')]
    loader = Mock(return_value=items)
    monkeypatch.setattr(profile.eval_lib, 'mlsum', loader)
    parent = checkpoint(tmp_path / 'parent')
    cache = Mock(return_value=parent)
    monkeypatch.setattr(profile, 'cached_checkpoint', cache)
    args = profile.parse_args(['generation', '--models', 'B1', '--n', '2', '--start', '3',
                               '--output-dir', str(tmp_path / 'generation')])
    return SimpleNamespace(args=args, gen=gen, torch=torch, events=events, timer=timer,
                           loader=loader, parent=parent, cache=cache, calls=calls,
                           tokenizer=tokenizer, references=references, tmp=tmp_path)


def test_defaults_and_selection():
    generation = profile.parse_args(['generation'])
    assert generation.models == ['B1', 'B2', 'M1', 'M2', 'M2n']
    assert (generation.n, generation.start, generation.batch_size, generation.max_new_tokens) == (20, 0, 1, 80)
    assert profile.parse_args(['merge']).models == ['M1', 'M2', 'M2n']
    assert profile.parse_args(['generation', '--models', ' M2n,B2 ']).models == ['M2n', 'B2']


@pytest.mark.parametrize('argv', [[], ['merge', '--models', 'B1'], ['generation', '--models', ''],
    ['generation', '--models', 'B1,B1'], ['generation', '--models', 'X'],
    ['generation', '--n', '0'], ['generation', '--start', '-1'],
    ['generation', '--max-new-tokens', '0'], ['generation', '--batch-size', '2']])
def test_invalid_arguments(argv):
    with pytest.raises(SystemExit):
        profile.parse_args(argv)


def test_generation_timing_tokens_warmup_memory_and_csv(offline):
    f = offline
    result = profile.profile_generation(f.args)[0]
    f.loader.assert_called_once_with('validation', 2, start=3)
    assert result['generated_tokens'] == 6  # 2+4; excludes 3-token prompts and 9-token warm-up.
    assert result['generation_seconds'] == 2
    assert result['tokens_per_second'] == 3
    assert result['peak_allocated_bytes'] == 123456
    assert result['peak_reserved_bytes'] == 234567
    assert result['peak_allocated_mb'] == pytest.approx(0.123456)
    assert result['peak_reserved_mb'] == pytest.approx(0.234567)
    assert result['gpu_name'] == 'Mock L4'
    assert f.timer.call_count == 4
    assert f.events == ['load', 'tokenize', 'transfer', 'generate', 'sync', 'reset',
                        'tokenize', 'transfer', 'sync', 'timer', 'generate', 'sync', 'timer',
                        'tokenize', 'transfer', 'sync', 'timer', 'generate', 'sync', 'timer', 'free']
    f.torch.cuda.reset_peak_memory_stats.assert_called_once_with(0)
    f.torch.cuda.max_memory_allocated.assert_called_once_with(0)
    kwargs = f.calls[0]
    assert kwargs['do_sample'] is False and kwargs['stop_strings'] == ['###']
    assert kwargs['max_new_tokens'] == 80 and kwargs['repetition_penalty'] == 1.0
    assert kwargs['eos_token_id'] == [151645, 151643]
    assert kwargs['temperature'] is None and kwargs['top_p'] is None and kwargs['top_k'] is None
    with (f.args.output_dir / 'generation_profile.csv').open() as stream:
        row = list(csv.DictReader(stream))[0]
    assert int(row['generated_tokens']) == 6 and float(row['tokens_per_second']) == 3
    assert int(row['peak_allocated_bytes']) == 123456
    assert int(row['peak_reserved_bytes']) == 234567
    assert float(row['peak_allocated_mb']) == pytest.approx(0.123456)
    assert float(row['peak_reserved_mb']) == pytest.approx(0.234567)
    meta = json.loads((f.args.output_dir / 'metadata.json').read_text())
    assert meta['sample_indices'] == [3, 4] and meta['split'] == 'validation'
    assert meta['status'] == 'completed' and meta['memory_unit'] == 'bytes'
    assert meta['memory_mb_unit'] == 'decimal MB' and meta['bytes_per_mb'] == 1_000_000
    assert not (f.args.output_dir / 'language_results.csv').exists()


def test_aggregate_throughput_uses_total_time(offline):
    offline.timer.side_effect = [10, 11, 20, 23]
    result = profile.profile_generation(offline.args)[0]
    assert result['tokens_per_second'] == 1.5  # (2+4)/(1+3), not mean(2/1, 4/3).
    assert result['generation_seconds'] == 4


def test_sequential_models_identical_prompts_and_cleanup(offline):
    f = offline
    f.args.models = list(profile.MODELS)
    rows = profile.profile_generation(f.args)
    assert [row['model_label'] for row in rows] == f.args.models
    assert all(ref() is None for ref in f.references)
    assert f.torch.cuda.empty_cache.call_count == 5
    prompts = [call.args[0][0] for call in f.tokenizer.call_args_list]
    assert prompts == ['birinci istem', 'birinci istem', 'ikinci istem'] * 5
    assert f.events.count('free') == f.events.count('load') == 5


def test_oom_fails_without_retry_or_partial_result(offline, monkeypatch):
    f = offline
    monkeypatch.setattr(profile, 'generate_once', Mock(side_effect=RuntimeError('CUDA out of memory')))
    with pytest.raises(RuntimeError, match='B1.*out of memory'):
        profile.profile_generation(f.args)
    assert profile.generate_once.call_count == 1
    f.torch.cuda.empty_cache.assert_called_once()
    assert not (f.args.output_dir / 'generation_profile.csv').exists()


def test_generation_keeps_completed_model_on_later_failure(offline):
    f = offline
    f.args.models = ['B1', 'B2']
    original = f.gen.load.side_effect
    calls = 0

    def load(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('checkpoint cannot be loaded')
        return original(path)

    f.gen.load.side_effect = load
    with pytest.raises(RuntimeError, match='B2.*checkpoint cannot be loaded'):
        profile.profile_generation(f.args)
    with (f.args.output_dir / 'generation_profile.csv').open() as stream:
        assert [row['model_label'] for row in csv.DictReader(stream)] == ['B1']
    assert json.loads((f.args.output_dir / 'metadata.json').read_text())['status'] == 'started'


def test_dataset_bounds_fail_before_loading(offline):
    offline.loader.side_effect = IndexError('out of range')
    with pytest.raises(ValueError, match='validation dataset'):
        profile.profile_generation(offline.args)
    offline.gen.load.assert_not_called()


def test_cuda_required_before_work(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    with pytest.raises(RuntimeError, match='CUDA is required'):
        profile.require_cuda()


def test_existing_directory_and_checkpoint_protection(offline):
    f = offline
    f.args.output_dir = f.parent
    with pytest.raises(FileExistsError):
        profile.prepare_output(f.args, f.gen)
    original = (f.parent / 'model.safetensors').read_bytes()
    f.args.output_dir = profile.PROJECT_ROOT / 'merged_models' / 'new_profile'
    with pytest.raises(ValueError, match='outside model checkpoint'):
        profile.prepare_output(f.args, f.gen)
    f.args.output_dir = f.tmp / 'existing'
    f.args.output_dir.mkdir()
    with pytest.raises(FileExistsError):
        profile.prepare_output(f.args, f.gen)
    assert (f.parent / 'model.safetensors').read_bytes() == original


def test_cached_checkpoint_local_offline_and_missing_shard(tmp_path, monkeypatch):
    parent = checkpoint(tmp_path / 'parent')
    monkeypatch.setattr(profile, 'PROJECT_ROOT', tmp_path)
    assert profile.cached_checkpoint('parent') == parent
    downloader = Mock(return_value=str(parent))
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=downloader))
    assert profile.cached_checkpoint('owner/model') == parent
    downloader.assert_called_once_with('owner/model', local_files_only=True)
    (parent / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'missing.safetensors'}}))
    with pytest.raises(FileNotFoundError, match='incomplete'):
        profile.cached_checkpoint('parent')
    with pytest.raises(FileNotFoundError, match='config'):
        profile.cached_checkpoint('merged_models/missing')
    downloader.side_effect = OSError('not cached')
    with pytest.raises(FileNotFoundError, match='not cached'):
        profile.cached_checkpoint('other/model')


@pytest.fixture
def merging(offline, monkeypatch):
    f = offline
    root = f.tmp / 'project'
    (root / 'configs').mkdir(parents=True)
    for label, (method, relative) in profile.MERGE_RECIPES.items():
        (root / relative).write_text(f'merge_method: {method}\nmodels:\n  - model: cached/parent\n'
                                    '  - model: merged_models/zero9_tr\ndtype: bfloat16\n')
    monkeypatch.setattr(profile, 'PROJECT_ROOT', root)
    monkeypatch.setattr(profile.shutil, 'which', lambda command: '/mock/mergekit-yaml')
    f.args = profile.parse_args(['merge', '--output-dir', str(f.tmp / 'merge')])
    outputs = []

    def run(command, **kwargs):
        output = Path(command[2])
        assert not output.exists()
        outputs.append(output)
        checkpoint(output)
        assert kwargs['env']['HF_HUB_OFFLINE'] == '1'
        assert kwargs['env']['TRANSFORMERS_OFFLINE'] == '1'
        assert kwargs['cwd'] == root
        assert command[3:] == profile.MERGE_FLAGS
        return SimpleNamespace(returncode=0)

    runner = Mock(side_effect=run)
    monkeypatch.setattr(profile.subprocess, 'run', runner)
    return SimpleNamespace(f=f, runner=runner, outputs=outputs, root=root)


def test_merge_recipes_timing_serialization_and_temporary_cleanup(merging):
    m, f = merging, merging.f
    assert profile.MERGE_RECIPES == {'M1': ('slerp', 'configs/slerp.yml'),
                                    'M2': ('linear', 'configs/evo.yml'),
                                    'M2n': ('linear', 'configs/evo_n.yml')}
    rows = profile.profile_merge(f.args)
    assert [row['merging_seconds'] for row in rows] == [1, 1, 1]
    assert [row['model_label'] for row in rows] == ['M1', 'M2', 'M2n']
    assert [row['merge_method'] for row in rows] == ['slerp', 'linear', 'linear']
    assert m.runner.call_count == 3 and f.timer.call_count == 6
    assert len(set(m.outputs)) == 3 and all(not path.parent.exists() for path in m.outputs)
    assert (f.parent / 'model.safetensors').read_bytes() == b'synthetic weights'
    assert sorted(path.name for path in f.args.output_dir.glob('*_merge.log')) == ['M1_merge.log', 'M2_merge.log', 'M2n_merge.log']
    with (f.args.output_dir / 'merge_profile.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 3
    info = json.loads((f.args.output_dir / 'metadata.json').read_text())
    assert info['status'] == 'completed'
    assert info['recipes']['M2n']['dtype'] == 'bfloat16'


@pytest.mark.parametrize('failure', ['exit', 'missing_output', 'exception'])
def test_merge_failure_never_records_success_and_cleans_only_owned_output(merging, failure):
    m, f = merging, merging.f
    sentinel = m.root / 'merged_models/evo'
    checkpoint(sentinel)
    original = (sentinel / 'model.safetensors').read_bytes()
    run = m.runner.side_effect

    def fail(command, **kwargs):
        if 'evo.yml' not in command[1]:
            return run(command, **kwargs)
        m.outputs.append(Path(command[2]))
        if failure == 'exception':
            raise OSError('subprocess unavailable')
        if failure == 'exit':
            checkpoint(Path(command[2]))
        return SimpleNamespace(returncode=1 if failure == 'exit' else 0)

    m.runner.side_effect = fail
    with pytest.raises((RuntimeError, FileNotFoundError, OSError)):
        profile.profile_merge(f.args)
    with (f.args.output_dir / 'merge_profile.csv').open() as stream:
        assert [r['model_label'] for r in csv.DictReader(stream)] == ['M1']
    assert all(not path.parent.exists() for path in m.outputs)
    assert (sentinel / 'model.safetensors').read_bytes() == original


def test_missing_cached_parent_prevents_subprocess(merging):
    m = merging
    m.f.cache.side_effect = FileNotFoundError('missing cached parent')
    with pytest.raises(FileNotFoundError, match='missing cached parent'):
        profile.profile_merge(m.f.args)
    m.runner.assert_not_called()
    m.f.timer.assert_not_called()


def test_repository_recipes_are_read_without_modification(offline):
    pytest.importorskip('yaml')
    before = {label: (profile.PROJECT_ROOT / relative).read_bytes()
              for label, (_, relative) in profile.MERGE_RECIPES.items()}
    for label, (method, _) in profile.MERGE_RECIPES.items():
        _, plan = profile.merge_plan(label)
        assert plan['method'] == method and plan['dtype'] == 'bfloat16'
        assert len(plan['parents']) == 2
    assert before == {label: (profile.PROJECT_ROOT / relative).read_bytes()
                      for label, (_, relative) in profile.MERGE_RECIPES.items()}
