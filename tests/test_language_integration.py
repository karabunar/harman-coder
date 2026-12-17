"""CPU-only preparation, verification, and orchestration safeguards; no real models."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_language_models as prepare
import verify_block_merge as verification
import language_pipeline as pipeline
import profile_efficiency as profiling


def checkpoint(path, config='{}'):
    path.mkdir(parents=True)
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
        (path / name).write_text(config)
    (path / 'model.safetensors').write_bytes(b'unchanged synthetic weights')
    return path


def test_normalization_preserves_b2_weights_and_original_config(tmp_path):
    code = checkpoint(tmp_path / 'B1', '{"origin":"B1"}')
    tr = checkpoint(tmp_path / 'B2', '{"origin":"original B2"}')
    before = (tr / 'model.safetensors').read_bytes()
    prepare.normalize_b2(code, tr)
    assert (tr / 'config.json').read_text() == '{"origin":"B1"}'
    assert (tr / '_orig/config.json').read_text() == '{"origin":"original B2"}'
    assert (tr / 'model.safetensors').read_bytes() == before
    prepare.normalize_b2(code, tr)
    (tr / 'config.json').write_text('changed')
    with pytest.raises(ValueError, match='normalization marker'):
        prepare.normalize_b2(code, tr)


def test_valid_checkpoint_reuse_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, 'MERGED', tmp_path)
    checkpoint(tmp_path / 'evo')
    downloader = Mock(side_effect=AssertionError('must not download'))
    monkeypatch.setattr(prepare, 'snapshot', downloader)
    assert prepare.ensure_model('evo') == tmp_path / 'evo'
    downloader.assert_not_called()


def test_snapshot_is_cache_only_by_default(tmp_path, monkeypatch):
    source = checkpoint(tmp_path / 'source')
    downloader = Mock(return_value=str(source))
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=downloader))
    prepare.snapshot('owner/model')
    assert downloader.call_args.kwargs['local_files_only'] is True
    prepare.snapshot('owner/model', download=True)
    assert downloader.call_args.kwargs['local_files_only'] is False


def test_incomplete_target_retained_until_valid_replacement(tmp_path):
    target = tmp_path / 'existing'
    target.mkdir()
    (target / 'keep.txt').write_text('preserve')
    staged = checkpoint(tmp_path / 'staged')
    with pytest.raises(FileExistsError):
        prepare.publish(staged, target)
    assert (target / 'keep.txt').read_text() == 'preserve'
    prepare.publish(staged, target, repair=True)
    assert prepare.usable(target) == target
    assert next(tmp_path.glob('existing_incomplete_*/keep.txt')).read_text() == 'preserve'


def test_failed_merge_preserves_incomplete_m1(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, 'MERGED', tmp_path)
    monkeypatch.setattr(prepare, 'require_bf16_cuda', lambda: None)
    monkeypatch.setattr(prepare.shutil, 'which', lambda command: '/mock/mergekit-yaml')
    target = tmp_path / 'slerp'
    target.mkdir()
    (target / 'keep').write_text('keep')
    monkeypatch.setattr(prepare.subprocess, 'run', Mock(side_effect=subprocess.CalledProcessError(1, 'mock')))
    with pytest.raises(subprocess.CalledProcessError):
        prepare.build_m1(tmp_path, repair=True)
    assert (target / 'keep').read_text() == 'keep'
    assert not list(tmp_path.glob('slerp_incomplete_*'))


def test_local_recipes_change_only_parent_paths(tmp_path):
    yaml = pytest.importorskip('yaml')
    code, tr = checkpoint(tmp_path / 'code'), checkpoint(tmp_path / 'tr')
    original = {name: (prepare.CONFIGS / name).read_bytes() for name in ('slerp.yml', 'evo.yml', 'evo_n.yml')}
    local = prepare.local_recipes(code, tr, tmp_path / 'recipes')
    for name in original:
        data = yaml.safe_load(original[name])
        data['models'][0]['model'] = str(code)
        data['models'][1]['model'] = str(tr)
        if 'base_model' in data:
            data['base_model'] = str(code)
        assert yaml.safe_load((local / name).read_text()) == data
        assert (prepare.CONFIGS / name).read_bytes() == original[name]
    prepare.local_recipes(code, tr, local)
    (local / 'slerp.yml').write_text('different')
    with pytest.raises(FileExistsError):
        prepare.local_recipes(code, tr, local)


def test_explicit_local_recipe_selection_is_backward_compatible(tmp_path, monkeypatch):
    yaml = pytest.importorskip('yaml')
    source = checkpoint(tmp_path / 'source')
    monkeypatch.setattr(profiling, 'cached_checkpoint', lambda identifier: source)
    local = tmp_path / 'recipes'
    local.mkdir()
    text = (prepare.CONFIGS / 'slerp.yml').read_text()
    (local / 'slerp.yml').write_text(text)
    before = dict(profiling.MERGE_RECIPES)
    path, plan = profiling.merge_plan('M1', local)
    assert path == local / 'slerp.yml' and plan['method'] == 'slerp'
    assert profiling.MERGE_RECIPES == before
    assert profiling.parse_args(['merge', '--recipe-dir', str(local)]).recipe_dir == local
    assert profiling.parse_args(['merge']).recipe_dir is None
    args = profiling.parse_args(['merge', '--recipe-dir', str(local), '--output-dir', str(tmp_path / 'profile')])
    monkeypatch.setattr(profiling, 'runtime_info', lambda gen: dict(packages={}))
    _, metadata = profiling.prepare_output(args, None)
    assert metadata['settings']['recipe_dir'] == str(local.resolve())


def test_tensor_comparison_tied_alias_and_formula():
    torch = pytest.importorskip('torch')
    actual = torch.tensor([2.01, 2.01])
    current = {'weight': actual, 'tied_alias': actual}
    reader = lambda *a, **kw: nullcontext(SimpleNamespace(keys=lambda: ['weight'], get_tensor=lambda key: torch.tensor([2., 2.])))
    errors = verification.tensor_errors(current, ['synthetic.safetensors'], 'cpu', torch, reader)
    assert errors == pytest.approx([.005], abs=1e-6)
    current['unverified'] = torch.ones(1)
    with pytest.raises(ValueError, match='Unverified tensor'):
        verification.tensor_errors(current, ['synthetic.safetensors'], 'cpu', torch, reader)


@pytest.mark.parametrize('relative_error', [.005, .02])
def test_verification_report_and_fixed_tolerance(tmp_path, monkeypatch, relative_error):
    torch = pytest.importorskip('torch')
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('TRANSFORMERS_OFFLINE', '1')
    monkeypatch.setattr(prepare, 'require_bf16_cuda', lambda: None)
    monkeypatch.setattr(prepare, 'usable', lambda path: path)
    monkeypatch.setattr(verification, 'MERGED', tmp_path)
    monkeypatch.setattr(verification, 'RESULTS', tmp_path)
    for name, suffix in [('evo', ''), ('evo_n', '_n')]:
        checkpoint(tmp_path / name)
        (tmp_path / f'evo_best{suffix}.json').write_text(json.dumps(dict(w=[.5] * 6)))
    model = SimpleNamespace(device='cpu', state_dict=lambda: {'w': torch.tensor([2 * (1 + relative_error)])})
    loader = Mock(return_value=(object(), model))
    monkeypatch.setitem(sys.modules, 'gen_utils', SimpleNamespace(load=loader))
    monkeypatch.setitem(sys.modules, 'block_merge', SimpleNamespace(LayerMerger=Mock(return_value=SimpleNamespace(apply=Mock()))))
    reader = lambda *a, **kw: nullcontext(SimpleNamespace(keys=lambda: ['w'], get_tensor=lambda key: torch.tensor([2.])))
    monkeypatch.setitem(sys.modules, 'safetensors', SimpleNamespace(safe_open=reader))
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())
    if relative_error > .01:
        with pytest.raises(ValueError, match='exceeds'):
            verification.verify(tmp_path / 'report.json')
        assert json.loads((tmp_path / 'report.json').read_text())[0]['max_rel_err'] > .01
        return
    report = verification.verify(tmp_path / 'report.json')
    assert [r['model_label'] for r in report] == ['M2', 'M2n']
    assert all(r['tolerance'] == .01 and r['max_rel_err'] < .01 for r in report)
    assert json.loads((tmp_path / 'report.json').read_text()) == report
    with pytest.raises(FileExistsError):
        verification.verify(tmp_path / 'report.json')


def test_completed_stage_hash_and_incomplete_protection(tmp_path):
    state = dict(completed={})
    output = tmp_path / 'output'
    action = Mock(side_effect=lambda: output.write_text('complete'))
    journal = tmp_path / 'state.json'
    pipeline.stage(state, journal, 'sample', [output], action)
    pipeline.stage(state, journal, 'sample', [output], action)
    action.assert_called_once()
    output.write_text('changed')
    with pytest.raises(ValueError, match='changed'):
        pipeline.stage(state, journal, 'sample', [output], action)
    with pytest.raises(FileExistsError):
        pipeline.stage(dict(completed={}), journal, 'other', [output], action)


def test_analysis_only_dispatch_never_prepares_models_or_gpu(tmp_path, monkeypatch):
    source = tmp_path / 'source/analysis/comparison_bootstrap_01'
    source.mkdir(parents=True)
    (source / 'model_comparison.csv').write_text('synthetic source')
    calls = []
    def execute(command, env):
        calls.append(command)
        assert command[:2] == ['scripts/analyze_language.py', 'figures']
        assert env['HF_HUB_OFFLINE'] == '1' and env['HF_DATASETS_OFFLINE'] == '1'
        Path(command[-1]).mkdir()
    monkeypatch.setattr(pipeline, 'execute', execute)
    monkeypatch.setattr(prepare, 'require_bf16_cuda', Mock(side_effect=AssertionError('GPU reached')))
    args = ['--analysis-only', '--input-dir', str(source.parent.parent), '--output-dir', str(tmp_path / 'redraw')]
    pipeline.main(args)
    pipeline.main(args)
    assert len(calls) == 1
    prepare.require_bf16_cuda.assert_not_called()
    with pytest.raises(ValueError, match='forbids'):
        pipeline.main(args + ['--allow-downloads'])


def test_recorded_artifacts_match_archive_manifest_and_exclude_raw_text():
    root = Path(__file__).resolve().parents[1] / 'results/l4_01'
    manifest = json.loads((root / 'source_manifest.json').read_text())
    assert len(list(root.rglob('*.png'))) == 8 and not list(root.rglob('*.jsonl'))
    assert len([r for r in manifest['files'] if r['path'].endswith('.jsonl') and not r['included']]) == 10
    for row in manifest['files']:
        path = root / row['path']
        if row['included']:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        else:
            assert not path.exists()


def test_csv_only_figures_with_no_raw_text_or_gpu(tmp_path, monkeypatch):
    pytest.importorskip('matplotlib')
    analysis = pipeline.analysis
    source = tmp_path / 'recorded'
    directories = {name: source / 'analysis' / name for name in ('convergence_01', 'comparison_bootstrap_01', 'efficiency_01')}
    for directory in directories.values():
        directory.mkdir(parents=True)
    for label in ('M2', 'M2n'):
        analysis.write_csv(directories['convergence_01'] / f'{label}_convergence.csv', [dict(
            generation=g, n_candidates=1 if g == 0 else 8, generation_best=40, generation_mean=30,
            best_so_far=40) for g in range(11)])
    comparison, hardware = [], []
    for i, label in enumerate(analysis.LABELS):
        comparison.append(dict(model_label=label, he_n=164, n_articles=250, pass_at_1=40 + i,
                               chrfpp=30 + i, ser=2, pareto_optimal=i == 4))
        row = dict(model_label=label, construction_applicable=i >= 2)
        for field in ('peak_allocated_mb', 'peak_reserved_mb', 'tokens_per_second', 'merging_seconds'):
            row[field + '_mean'] = None if field == 'merging_seconds' and i < 2 else 3
            row[field + '_sd'] = None
        hardware.append(row)
    analysis.write_csv(directories['comparison_bootstrap_01'] / 'model_comparison.csv', comparison)
    analysis.write_csv(directories['efficiency_01'] / 'efficiency_summary.csv', hardware)
    (directories['efficiency_01'] / 'metadata.json').write_text(json.dumps(dict(generation_settings=dict(gpu='Mock GPU'))))
    before = pipeline.fingerprints([source])
    monkeypatch.setattr(analysis.eval_lib, 'chrfpp', Mock(side_effect=AssertionError('No corpus scoring in figures mode')))
    monkeypatch.setattr(prepare, 'require_bf16_cuda', Mock(side_effect=AssertionError('No GPU in figures mode')))
    output = tmp_path / 'redraw'
    analysis.main(['figures', '--recorded-dir', str(source), '--output-dir', str(output)])
    assert len(list(output.rglob('*.png'))) == 8
    assert pipeline.fingerprints([source]) == before
    assert not list(output.rglob('*.jsonl'))
    assert analysis.read_json(output / 'metadata.json')['raw_jsonl_required'] is False
    analysis.eval_lib.chrfpp.assert_not_called()
    prepare.require_bf16_cuda.assert_not_called()
