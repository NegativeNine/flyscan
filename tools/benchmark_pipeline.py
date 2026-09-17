#!/usr/bin/env python3
"""Run actual v0.4 and current pipelines in separate processes on the same fixtures.

Includes cold startup, raw parsing, training, artifact publication and evaluation.
Both runs use artificial wiring and generated v3 records. This is NOT security
accuracy, a real EMBER2024 benchmark, or a forecast for another host.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time


def child(args):
    sys.path.insert(0, str(args.source / 'src'))
    import numpy as np
    from flysec.ember_data import read_raw_dataset
    from flysec.ember_model import train_ember, evaluate_ember, load_ember_model
    start = time.perf_counter()
    data = read_raw_dataset(args.raw, data_kind='synthetic_test_fixture')
    prepared = time.perf_counter() - start
    brain = args.raw.parent / 'brain'
    result = train_ember(data, brain, args.output / 'model', epochs=args.epochs,
                         batch_size=args.batch_size, workers=args.workers,
                         threads=args.workers, lightgbm=args.lightgbm,
                         allow_synthetic_brain=True, allow_synthetic_data=True)
    trained = time.perf_counter() - start - prepared
    evaluation = evaluate_ember(data, args.output / 'model', args.output / 'holdouts.json',
                         batch_size=args.batch_size, workers=args.workers,
                         threads=args.workers, allow_synthetic_brain=True, allow_synthetic_data=True)
    evaluated = time.perf_counter() - start - prepared - trained
    model = load_ember_model(args.output / 'model', allow_synthetic_brain=True, allow_synthetic_data=True)
    hashes = {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
              for key, value in sorted(model.arrays.items())}
    output = {'preparation_seconds': prepared, 'training_seconds': trained,
              'evaluation_seconds': evaluated, 'phases': result['metrics']['phase_seconds'],
              'array_sha256': hashes,
              'metrics': {role: item['metrics'] for role, item in evaluation['partitions'].items()},
              'prepared_dat_files_written': len(list(args.output.rglob('*.dat')))}
    (args.output / 'timing.json').write_text(json.dumps(output, indent=2)+'\n')


def generate(args, root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
    import numpy as np
    from flysec.ember_demo import fixture_record, TRAIN_DAYS
    from flysec.ember_features import FILE_TYPES
    from flysec.io_utils import canonical_json, write_json
    from flysec.demo import _synthetic_graph
    from flysec.brain import prepare_brain
    raw = root / 'raw'; raw.mkdir()
    index = 0
    specs = [(f'{day.isoformat()}_train_fixture.jsonl', day.isoformat(), args.train_samples//6,
              'train') for day in TRAIN_DAYS]
    specs += [('2024-09-22_test_fixture.jsonl','2024-09-22',args.test_samples,'test'),
              ('challenge_fixture.jsonl','2024-11-03',64,'challenge')]
    for name, day, count, role in specs:
        with (raw/name).open('wb') as stream:
            for row in range(count):
                label = 1 if role == 'challenge' else (row//6)%2
                record = fixture_record(index, label, day, kind=FILE_TYPES[row%6])
                stream.write(canonical_json(record)+b'\n')
                index += 1
    write_json(raw/'SYNTHETIC_WARNING.json', {'warning':'Generated inputs. Not real EMBER2024.'})
    graph = root / 'graph'; graph.mkdir()
    _synthetic_graph(graph, args.neurons)
    prepare_brain(graph/'edges.csv',graph/'provenance.json',root/'brain',neurons=args.neurons,
                  allow_synthetic=True)
    return {'train':(args.train_samples//6)*6,'test':args.test_samples,'challenge':64,
            'raw_input_bytes':sum(p.stat().st_size for p in raw.glob('*.jsonl'))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-source',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train-samples',type=int,default=8190)
    p.add_argument('--test-samples',type=int,default=1020)
    p.add_argument('--neurons',type=int,default=2048)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=2048)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--lightgbm',action='store_true')
    p.add_argument('--keep-fixtures',action='store_true')
    p.add_argument('--source',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--raw',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.source:
        child(a);return
    if not a.baseline_source or not (a.baseline_source/'src/flysec/ember_model.py').is_file():
        p.error('Provide the actual extracted v0.4 source with --baseline-source')
    if a.output.exists():p.error('Output exists')
    if not (60<=a.train_samples<=100000 and 12<=a.test_samples<=20000 and 8<=a.neurons<=10000
            and 1<=a.repeats<=10 and 1<=a.epochs<=100):p.error('Invalid dimensions')
    a.output.mkdir(parents=True)
    counts=generate(a,a.output)
    current=Path(__file__).resolve().parents[1]
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    runs={'v040':[],'v050':[]}
    for repeat in range(a.repeats):
        # Alternate order to reduce consistent temperature or cache-order bias.
        items=[('v040',a.baseline_source),('v050',current)]
        if repeat%2:items.reverse()
        for name,source in items:
            dest=a.output/f'{name}-{repeat}';dest.mkdir()
            cmd=[sys.executable,str(Path(__file__).resolve()),'--source',str(source.resolve()),
                 '--raw',str((a.output/'raw').resolve()),'--output',str(dest.resolve()),
                 '--epochs',str(a.epochs),'--batch-size',str(a.batch_size),'--workers',str(a.workers)]
            if a.lightgbm:cmd+=['--lightgbm']
            start=time.perf_counter()
            with (dest/'stderr.log').open('w') as err, (dest/'stdout.log').open('w') as out:
                subprocess.run(cmd,env=env,stdout=out,stderr=err,check=True)
            elapsed=time.perf_counter()-start
            run=json.loads((dest/'timing.json').read_text());run['process_wall_seconds']=elapsed
            runs[name].append(run)
            print(name,repeat,round(elapsed,3),flush=True)
    summary={'warning':'SYNTHETIC PIPELINE ONLY. Artificial wiring, generated feature records. No real-data accuracy.',
             'counts':counts,'neurons':a.neurons,'epochs':a.epochs,'workers':a.workers,
             'batch_size':a.batch_size,'lightgbm':a.lightgbm,'repeats':a.repeats,'runs':runs,
             'cold_start_included':True,'native_jit_compilation_included':True}
    for field in ('process_wall_seconds','preparation_seconds','training_seconds','evaluation_seconds'):
        old=statistics.median(r[field] for r in runs['v040'])
        new=statistics.median(r[field] for r in runs['v050'])
        summary[field]={'v040_median':old,'v050_median':new,'speedup':old/new}
    summary['model_arrays_bit_identical']=all(r['array_sha256']==runs['v040'][0]['array_sha256']
                                             for side in runs.values() for r in side)
    summary['held_out_metrics_identical']=all(r['metrics']==runs['v040'][0]['metrics']
                                             for side in runs.values() for r in side)
    summary['limitations']=['Small generated corpus and artificial ring graph.',
                            'Normalizations, training parameters and splits are matched.',
                            'Does not project full-dataset, physical-NUMA or 1 TB results.',
                            'Process startup and JIT initialization are included, unlike steady-state component timings.']
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if not a.keep_fixtures:
        for name in ('raw','graph','brain'):shutil.rmtree(a.output/name)
        for dest in a.output.glob('v0*-*'):
            shutil.rmtree(dest/'model')
    print(json.dumps({k:v for k,v in summary.items() if isinstance(v,dict) and 'speedup' in v},indent=2))

if __name__=='__main__':main()
