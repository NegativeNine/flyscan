#!/usr/bin/env python3
"""Compare against v0.4.0 using artificial graphs and random numeric vectors.

No disk latency is simulated. Both versions start with RAM inputs. Default
batch size and worker count are held constant; the new inner tile is separate.
Optionally pass the actual v0.4 source directory to compare its full vectorizer.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from flysec.brain import Brain
from flysec.ember_model import StaticReservoir, _raw, choose_threshold, classification_metrics
from flysec.ember_demo import fixture_record
from flysec.ember_features import vectorize
from flysec.ranking import ScoreRanking
from flysec.runtime import Runtime, memory_status
from flysec.io_utils import sha256_file


def old_encode(r, x):
    """Literal v0.4.0 kernel, not the older v0.3 baseline."""
    drive = r.input_map.dot(np.ascontiguousarray(x.T))
    state = np.zeros_like(drive)
    total = np.zeros_like(drive)
    leak = r.brain.leak
    for step in range(r.steps):
        activity = r.recurrent.dot(state) if step else np.zeros_like(drive)
        activity += drive
        np.tanh(activity, out=activity)
        activity *= leak
        state *= 1-leak
        state += activity
        total += state
    result = np.empty((len(x), 2 * drive.shape[0]), dtype=np.float32)
    total /= r.steps
    result[:, :drive.shape[0]] = total.T
    result[:, drive.shape[0]:] = state.T
    return result


def old_all(r, x, batch_size, workers):
    result = np.empty((len(x), 2*r.recurrent.shape[0]), np.float32)
    def run(a, b):
        result[a:b] = old_encode(r, x[a:b])
    ranges = ((a, min(len(x), a+batch_size)) for a in range(0, len(x), batch_size))
    if workers == 1 or len(x) <= batch_size:
        for a, b in ranges:
            run(a, b)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending = deque()
            for a, b in ranges:
                pending.append(executor.submit(run, a, b))
                if len(pending) >= 2*workers:
                    pending.popleft().result()
            while pending:
                pending.popleft().result()
    return result


def old_threshold(y, scores, target):
    order=np.argsort(-scores,kind='stable'); ranked=scores[order]
    ends=np.r_[np.flatnonzero(ranked[:-1]!=ranked[1:]),len(ranked)-1]
    tp=np.r_[0,np.cumsum(y[order]==1)[ends]];fp=np.r_[0,np.cumsum(y[order]==0)[ends]]
    thresholds=np.r_[np.nextafter(1.,np.inf),ranked[ends]]
    valid=np.flatnonzero(fp/np.sum(y==0)<=target+1e-12)
    best=valid[np.lexsort((thresholds[valid],-fp[valid],tp[valid]))[-1]]
    return float(thresholds[best])


def measure(function, repeats):
    times, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter()-start)
    return result, {'median_seconds': statistics.median(times), 'runs_seconds': times}


def load_reference(source):
    source = Path(source)
    path = source / 'src/flysec/ember_features.py'
    if not path.is_file():
        raise ValueError('--baseline-source must be the extracted v0.4.0 flysec directory')
    spec = importlib.util.spec_from_file_location('flysec._baseline_features_040', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, sha256_file(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples', type=int, default=8192)
    p.add_argument('--neurons', type=int, default=2048)
    p.add_argument('--degree', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=2048)
    p.add_argument('--neural-batch-size', type=int)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--baseline-source', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Output already exists')
    if not (1 <= a.samples <= 32768 and 32 <= a.neurons <= 10000 and 1 <= a.degree <= a.neurons
            and 1 <= a.repeats <= 20 and 8 <= a.batch_size <= 65536):
        p.error('Invalid benchmark dimensions')
    runtime = Runtime.create(a.workers)
    # This is a deliberately conservative small-benchmark allocation guard.
    planned = a.samples*(2568*40 + a.neurons*40) + runtime.workers*a.batch_size*(2568*32 + a.neurons*48) + 256*1024**2
    runtime.check(planned, stage='synthetic benchmark')
    rng = np.random.default_rng(42)
    cols = np.concatenate([rng.choice(a.neurons, a.degree, replace=False) for _ in range(a.neurons)])
    rows = np.repeat(np.arange(a.neurons), a.degree)
    w = sparse.csr_matrix((np.full(len(rows), .9/a.degree), (rows, cols)), shape=(a.neurons, a.neurons))
    brain = Brain(w, np.zeros((a.neurons,8)), list(map(str,range(a.neurons))),
                  {'dynamics':{'leak':.5},'source':{'data_kind':'synthetic_test_fixture'}})
    r = StaticReservoir.create(brain,42,8)
    r.neural_batch_size = a.neural_batch_size
    x = rng.normal(size=(a.samples,2568))
    output = {'warning':'ARTIFICIAL graphs, generated records, random vectors. Not EMBER2024 accuracy or 1-TB-host throughput.',
              'configuration':vars(a) | {'output':str(a.output), 'baseline_source':str(a.baseline_source),
                                        'effective_workers':runtime.workers, 'active_outer_workers':min(runtime.workers,(a.samples+a.batch_size-1)//a.batch_size)},
              'environment':{'python':platform.python_version(),'platform':platform.platform(),
                             'versions':{n:version(n) for n in ['numpy','scipy','scikit-learn','threadpoolctl']},
                             'memory':memory_status(), 'physical_cpu_capacity':runtime.threads}}
    with threadpool_limits(limits=1):
        start=time.perf_counter(); r.encode(x[:8]); output['kernel_first_call_seconds']=time.perf_counter()-start
        before, old = measure(lambda:old_all(r,x,a.batch_size,runtime.workers),a.repeats)
        after, new = measure(lambda:r.encode_all(x,batch_size=a.batch_size,workers=runtime.workers),a.repeats)
        np.testing.assert_allclose(before,after,atol=1e-7,rtol=1e-6)
        output['reservoir']={'v040':old,'v050':new,'speedup':old['median_seconds']/new['median_seconds'],
                             'max_absolute_difference':float(np.max(np.abs(before-after))),
                             'bit_identical':bool(np.array_equal(before,after))}
        del before,after
        def old_raw():
            values = np.asarray(x,dtype=np.float64)
            if not np.isfinite(values).all() or np.max(np.abs(values),initial=0)>1e20:
                raise ValueError('bad values')
            return np.sign(values)*np.log1p(np.abs(values))
        before, old = measure(old_raw,a.repeats)
        after, new = measure(lambda:_raw(x),a.repeats)
        np.testing.assert_array_equal(before,after)
        output['signed_log_transform']={'v040':old,'v050':new,'speedup':old['median_seconds']/new['median_seconds']}
        del before,after,x
        # Old reporting sorted once per operating point and again for each
        # AUC/AP. Time those public sklearn curves, with tied validation scores.
        labels=np.tile(np.array([0,1],np.int8),250000)
        scores=rng.integers(0,100000,len(labels))/100000.
        budgets=(.01,.001,.0001)
        def repeated():
            values=[]
            for budget in budgets:
                t=old_threshold(labels,scores,budget)
                values.append((t,float(roc_auc_score(labels,scores)),float(average_precision_score(labels,scores))))
            return values
        def cached():
            rank=ScoreRanking.create(labels,scores)
            return [(rank.choose(budget),rank.auc,rank.ap) for budget in budgets]
        before,old=measure(repeated,a.repeats);after,new=measure(cached,a.repeats)
        np.testing.assert_allclose(before,after,atol=1e-14,rtol=1e-14)
        output['operating_point_ranking']={'repeated_curves':old,'single_ordering':new,
                                          'speedup':old['median_seconds']/new['median_seconds']}
        if a.baseline_source:
            reference,fingerprint=load_reference(a.baseline_source)
            records=[fixture_record(i,i%2,'2024-01-07',kind=('Win32','ELF','Win64','PDF','Dot_Net','APK')[i%6]) for i in range(1024)]
            before,old=measure(lambda:np.stack([reference.vectorize(v) for v in records]),a.repeats)
            after,new=measure(lambda:np.stack([vectorize(v) for v in records]),a.repeats)
            np.testing.assert_array_equal(before,after)
            output['feature_vectorizer']={'v040_source_sha256':fingerprint,'v040':old,'v050':new,
                                          'speedup':old['median_seconds']/new['median_seconds'],
                                          'bit_identical':True,'synthetic_records':len(records)}
    output['limitations']=['Component timings, not a full-dataset speedup.',
                           'Compilation is recorded separately; steady-state measurements run after warmup.',
                           'Both reservoir cases use identical outer batches, workers, weights, inputs and precision.',
                           'Operating-point timing compares repeated score orderings with one cached ordering.',
                           'Raw parsing, process-pool startup, LightGBM and SGD are not timed by this tool.']
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({key:v.get('speedup') for key,v in output.items() if isinstance(v,dict) and 'speedup' in v},indent=2))

if __name__=='__main__':
    main()
