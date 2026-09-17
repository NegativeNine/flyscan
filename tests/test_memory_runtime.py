"""RAM-only execution, thread correctness, memory admission and CLI integration."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from flysec.brain import load_brain, prepare_brain
from flysec.cli import main
from flysec.demo import _synthetic_graph
from flysec.ember_data import load_dataset, prepare_dataset, read_raw_dataset
from flysec.ember_demo import write_fixture, TEST_NAME
from flysec.ember_model import StaticReservoir, load_ember_model, train_ember, evaluate_ember
from flysec.io_utils import FlySecError, read_json, sha256_buffer
from flysec.runtime import Runtime, parallel_batches, training_memory_plan, GIB


@pytest.fixture(scope='module')
def memory_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp('ram-only')
    write_fixture(root/'raw')
    prepare_dataset(root/'raw', root/'dataset', data_kind='synthetic_test_fixture')
    (root/'graph').mkdir()
    _synthetic_graph(root/'graph',32)
    prepare_brain(root/'graph/edges.csv',root/'graph/provenance.json',root/'brain',
                  neurons=32,allow_synthetic=True)
    return root


def test_raw_and_persisted_snapshots_have_same_identity(memory_bundle):
    with read_raw_dataset(memory_bundle/'raw',data_kind='synthetic_test_fixture') as raw, \
            load_dataset(memory_bundle/'dataset',allow_synthetic=True) as saved:
        assert raw.manifest['dataset_id'] == saved.manifest['dataset_id']
        assert raw.nbytes == saved.nbytes
        assert raw.metadata == saved.metadata
        for split, values in raw.arrays.items():
            for name,array in values.items():
                np.testing.assert_array_equal(array,saved.arrays[split][name])
                assert isinstance(array,np.ndarray) and not isinstance(array,np.memmap)
                assert not array.flags.writeable
                assert not saved.arrays[split][name].flags.writeable


def test_loaded_arrays_survive_deletion_of_source_files(memory_bundle,tmp_path):
    shutil.copytree(memory_bundle/'dataset',tmp_path/'d')
    with load_dataset(tmp_path/'d',allow_synthetic=True) as data:
        expected=data.arrays['train']['features'].copy()
        shutil.rmtree(tmp_path/'d')
        np.testing.assert_array_equal(data.arrays['train']['features'],expected)
        train_ember(data,memory_bundle/'brain',tmp_path/'model',epochs=1,batch_size=32,workers=2,
                    allow_synthetic_brain=True,allow_synthetic_data=True)
        report=evaluate_ember(data,tmp_path/'model',tmp_path/'eval.json',batch_size=32,
                              allow_synthetic_brain=True,allow_synthetic_data=True)
        assert report['partitions']['challenge']['positive_only']


def test_all_ember_stages_refuse_to_use_numpy_memmap(memory_bundle,tmp_path,monkeypatch):
    class ForbiddenMemmap(np.memmap):
        def __new__(cls,*args,**kwargs):
            raise AssertionError('A memory map was opened')
    monkeypatch.setattr(np,'memmap',ForbiddenMemmap)
    with read_raw_dataset(memory_bundle/'raw',data_kind='synthetic_test_fixture') as data:
        result=train_ember(data,memory_bundle/'brain',tmp_path/'m',epochs=2,batch_size=32,workers=2,
                           allow_synthetic_brain=True,allow_synthetic_data=True)
        evaluate_ember(data,tmp_path/'m',tmp_path/'eval.json',batch_size=32,workers=2,
                       allow_synthetic_brain=True,allow_synthetic_data=True)
    assert result['metrics']['execution_memory']['storage'].startswith('anonymous RAM')
    assert not list((tmp_path/'m').rglob('*.dat'))
    assert not any('cache' in p.name for p in (tmp_path/'m').rglob('*'))
    with load_dataset(memory_bundle/'dataset',allow_synthetic=True) as loaded:
        assert loaded.arrays['train']['features'].shape==(138,2568)


def test_no_repeated_raw_transform_during_head_epochs(memory_bundle,tmp_path,monkeypatch):
    import flysec.ember_model as module
    original=module._fit_heads
    def checked(*args,**kwargs):
        with monkeypatch.context() as patch:
            def forbid(*a,**k):
                raise AssertionError('Repeated normalization during an SGD epoch')
            patch.setattr(module,'_standardize',forbid)
            patch.setattr(module,'_raw',forbid)
            return original(*args,**kwargs)
    monkeypatch.setattr(module,'_fit_heads',checked)
    train_ember(memory_bundle/'dataset',memory_bundle/'brain',tmp_path/'m',epochs=3,batch_size=32,
                 workers=2,allow_synthetic_brain=True,allow_synthetic_data=True)


def test_worker_count_does_not_change_fitted_weights(memory_bundle,tmp_path):
    flags=dict(epochs=2,batch_size=16,allow_synthetic_brain=True,allow_synthetic_data=True)
    for workers in (1,2):
        train_ember(memory_bundle/'dataset',memory_bundle/'brain',tmp_path/str(workers),workers=workers,**flags)
    a=load_ember_model(tmp_path/'1',allow_synthetic_brain=True,allow_synthetic_data=True)
    b=load_ember_model(tmp_path/'2',allow_synthetic_brain=True,allow_synthetic_data=True)
    for key in a.arrays:
        np.testing.assert_array_equal(a.arrays[key],b.arrays[key])
    assert a.manifest['thresholds']==b.manifest['thresholds']
    assert a.manifest['training']['selection']==b.manifest['training']['selection']


def test_parallel_reservoir_matches_previous_math(memory_bundle):
    brain=load_brain(memory_bundle/'brain',allow_synthetic=True)
    r=StaticReservoir.create(brain,42,8)
    x=np.random.default_rng(1).normal(size=(120,2568))
    drive=r.input_map.dot(x.T).T
    state,total=np.zeros_like(drive),np.zeros_like(drive)
    for _ in range(r.steps):
        state=(1-brain.leak)*state+brain.leak*np.tanh(brain.weights.dot(state.T).T+drive)
        total+=state
    reference=np.c_[total/r.steps,state].astype(np.float32)
    serial=r.encode_all(x,batch_size=16,workers=1)
    parallel=r.encode_all(x,batch_size=16,workers=2)
    np.testing.assert_array_equal(serial,parallel)
    np.testing.assert_allclose(reference,parallel,rtol=1e-6,atol=1e-7)
    for matrix in (r.input_map,r.recurrent):
        assert not matrix.data.flags.writeable
        assert not matrix.indices.flags.writeable
        assert not matrix.indptr.flags.writeable


def test_parallel_work_has_disjoint_ordered_rows():
    target=np.zeros(123,dtype=int)
    def fill(start,end):
        target[start:end]=np.arange(start,end)
    parallel_batches(123,7,3,fill)
    np.testing.assert_array_equal(target,np.arange(123))


def test_parallel_exceptions_propagate():
    def explode(start,end):
        if start==8:
            raise FlySecError('intentional worker exception')
    with pytest.raises(FlySecError,match='intentional'):
        parallel_batches(100,8,2,explode)


@pytest.mark.parametrize('kwargs',[{'workers':0},{'workers':True},{'threads':-2},{'threads':513},
                                   {'memory_budget_gib':float('nan')},{'memory_budget_gib':0}])
def test_runtime_validates_policy(kwargs):
    with pytest.raises(FlySecError):
        Runtime.create(**kwargs)


def test_runtime_cannot_allocate_based_on_host_ram_above_container_limit(monkeypatch):
    import flysec.runtime as module
    monkeypatch.setattr(module,'memory_status',lambda:{'total_bytes':4*GIB,'available_bytes':2*GIB,
                          'swap_total_bytes':0,'cgroup_limited':True})
    with pytest.raises(FlySecError,match='No disk fallback'):
        Runtime.create(memory_budget_gib=800).check(3*GIB)
    admitted=Runtime.create(memory_budget_gib=800).check(GIB)
    assert admitted['effective_budget_bytes']==int(.8*2*GIB)


def test_explicit_budget_is_total_workload_not_extra_free_memory(monkeypatch):
    import flysec.runtime as module
    monkeypatch.setattr(module,'memory_status',lambda:{'available_bytes':100*GIB})
    with pytest.raises(FlySecError,match='RAM-only'):
        Runtime.create(memory_budget_gib=1).check(2*GIB,resident_bytes=GIB)


def test_load_fails_before_array_allocation_when_memory_insufficient(memory_bundle,monkeypatch):
    import flysec.runtime as module
    monkeypatch.setattr(module,'memory_status',lambda:{'available_bytes':1024})
    monkeypatch.setattr(np,'fromfile',lambda *a,**k:pytest.fail('Allocated before admission check'))
    with pytest.raises(FlySecError,match='RAM-only'):
        load_dataset(memory_bundle/'dataset',allow_synthetic=True)


def test_memory_plan_accounts_for_normalized_caches_and_workers():
    a=training_memory_plan(1000,100000,256,workers=1,batch_size=32)
    b=training_memory_plan(1000,100000,512,workers=4,batch_size=32,lightgbm=True)
    assert a['components_bytes']['normalized_inputs_float64']==1000*2568*8
    assert 'neural_features_float32' not in a['components_bytes']
    assert a['components_bytes']['standardized_neural_features_float64']==1000*512*8
    assert b['estimated_peak_bytes']>a['estimated_peak_bytes']
    assert 'lightgbm_native_estimate' in b['components_bytes']


def test_cli_raw_training_and_holdout_reuse_create_no_prepared_dataset(memory_bundle,tmp_path,capsys):
    result=main(['train-ember','--input',str(memory_bundle/'raw'),'--brain',str(memory_bundle/'brain'),
                 '--output',str(tmp_path/'m'),'--evaluate-output',str(tmp_path/'r.json'),'--epochs','1',
                 '--batch-size','32','--workers','2','--threads','2','--allow-synthetic-brain','--allow-synthetic-data'])
    assert result==0
    output=json.loads(capsys.readouterr().out)
    assert output['prepared_dataset_written'] is False
    assert output['metrics']['holdouts_evaluated'] is False
    assert output['evaluation']['partitions']['test']['metrics']['fly']['samples']==40
    assert not list(tmp_path.rglob('*.dat'))
    assert (tmp_path/'m/dataset-manifest.json').exists()
    assert main(['evaluate-ember','--input',str(memory_bundle/'raw'),'--model',str(tmp_path/'m'),
                 '--output',str(tmp_path/'again.json'),'--batch-size','32',
                 '--allow-synthetic-brain','--allow-synthetic-data'])==0
    capsys.readouterr()
    assert read_json(tmp_path/'again.json')['partitions']==read_json(tmp_path/'r.json')['partitions']


def test_memory_plan_cli_does_not_allocate_corpus(capsys,monkeypatch):
    monkeypatch.setattr(np,'empty',lambda *a,**k:pytest.fail('allocated arrays in plan'))
    assert main(['memory-plan','--memory-budget-gib','800','--neurons','2048','--lightgbm'])==0
    result=json.loads(capsys.readouterr().out)
    assert result['estimated_peak_gib']>300
    assert 'fits_current_machine' in result


def test_prepared_loader_hashes_loaded_bytes_not_a_separate_file_pass(memory_bundle,monkeypatch):
    import flysec.ember_data as module
    monkeypatch.setattr(module,'sha256_file',lambda *a,**k:pytest.fail('unnecessary second file pass'))
    with load_dataset(memory_bundle/'dataset',allow_synthetic=True) as d:
        a=d.arrays['train']['features']
        assert sha256_buffer(a)==d.manifest['files']['train.features.dat']


def test_close_releases_owned_references(memory_bundle):
    d=load_dataset(memory_bundle/'dataset',allow_synthetic=True)
    assert d.nbytes>0
    d.close()
    assert d.arrays=={} and d.metadata=={} and d.nbytes==0


def test_primary_smoke_runs_without_prepared_dataset(tmp_path):
    from flysec.ember_demo import smoke_test_ember
    result=smoke_test_ember(tmp_path/'smoke')
    assert result['prepared_dataset_written'] is False
    assert result['execution_storage']=='RAM only'
    assert result['held_out_samples']=={'test':40,'challenge':12}
    assert not list((tmp_path/'smoke').rglob('*.dat'))
    assert len((tmp_path/'smoke/scores.jsonl').read_text().splitlines())==40
