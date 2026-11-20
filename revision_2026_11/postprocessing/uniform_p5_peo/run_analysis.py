"""Finite, failure-isolated analysis queue for completed non-P4 archives."""
from pathlib import Path
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[name]='1'
import argparse, collections, concurrent.futures, hashlib, json, shutil, subprocess, sys, time, traceback
import psutil
import pandas as pd
import numpy as np
import engine
from engine import write, sha, now, progress
from sources import Source, read_json

B=Path(__file__).resolve().parents[1]
C=read_json(B/'protocol.json')

def key(j):return f"{j['study']}/{j['slot_id']}/packing_{j['packing']:02d}"
def jobs():return read_json(B/'analysis_manifest.json')['jobs']

def inventory():
    inputs=Path(C['input_junction']);batch=[];pending=[];errors=[]
    for study in ['PEO','P5','uniform']:
        if study=='uniform':
            root=inputs/'iScience_60x3_100ns_uniform_20261021'/'results'
            manifest_path=root.parent/'campaign_manifest.json'
        else:
            root=inputs/'iScience_PEO_P5_4070_20261102'/study
            manifest_path=B/'source_metadata'/f'{study}_campaign_manifest.json'
        m=read_json(manifest_path);mh=sha(manifest_path)
        for sj in m['jobs']:
            slot=sj.get('slot_id',f"Traj_{sj['trajectory_id']}")
            p=root/slot/f"packing_{sj['packing']:02d}"
            if not (p/'archive_receipt.json').exists():
                pending.append({'study':study,'slot_id':slot,'packing':sj['packing']});continue
            r=read_json(p/'archive_receipt.json')
            j={'study':study,'slot_id':slot,'packing':sj['packing'],'trajectory_id':sj['trajectory_id'],
               'kind':sj['kind'],'source_root':str(p),'scientific_job':sj,
               'campaign_manifest_sha256':mh,'archive_manifest_sha256':r['archive_manifest_sha256']}
            try:
                source=Source(j)
                j['production_xtc_bytes']=sum(source.entries[s]['bytes'] for s in source.xtc_rel)
                j['production_segments']=source.xtc_rel
                j['protocol_checks']=source.protocol_checks
                batch.append(j)
            except Exception:
                errors.append({'job':j,'traceback':traceback.format_exc()})
    assert len({key(j) for j in batch})==len(batch)
    # Finish reference packings first; interleave the other studies afterwards.
    refs=[j for j in batch if j['study']=='PEO']
    u=[j for j in batch if j['study']=='uniform'];p5=[j for j in batch if j['study']=='P5']
    priority=next((j for j in u if j['kind']=='continuation'),None)
    ordered=refs[:1]+([priority] if priority else [])+refs[1:]
    if priority:u.remove(priority)
    while u or p5:
        if p5:ordered.append(p5.pop(0))
        if u:ordered.append(u.pop(0))
    result={'created_utc':now(),'jobs':ordered,'counts':dict(collections.Counter(j['study'] for j in ordered)),
            'not_yet_archived':pending,'inventory_errors':errors,'planned_jobs':243,
            'exclusions':['P4 campaign','superseded nonuniform 20261020 campaign','validation_fixture'],
            'scope':'Only completed, verified archived jobs at inventory time. Pending MD is untouched.'}
    write(B/'analysis_manifest.json',result)
    print(json.dumps({'counts':result['counts'],'pending':len(pending),'errors':len(errors)}))
    assert not errors,'Some archived jobs failed inventory; review before release'

def release_check():
    gate=read_json(B/'release_gate.json')
    assert gate['passed'] and gate['numerical_tests_passed'] and gate['pilot_QA_passed']
    assert sha(B/'protocol.json')==gate['protocol_sha256']
    assert sha(B/'analysis_manifest.json')==gate['analysis_manifest_sha256']
    for name,h in gate['scripts'].items():assert sha(B/'scripts'/name)==h,name

def publish(dest):
    entries=[]
    excluded={'progress.json','worker.log','complete.json','failure.json','derived_manifest.json','derived_archive_receipt.json'}
    for p in sorted(dest.iterdir()):
        if p.is_file() and p.name not in excluded:
            entries.append({'relative':p.name,'bytes':p.stat().st_size,'sha256':sha(p)})
    write(dest/'derived_manifest.json',{'files':entries,'protocol_sha256':sha(B/'protocol.json'),'created_utc':now()})
    for e in entries:assert sha(dest/e['relative'])==e['sha256']
    write(dest/'derived_archive_receipt.json',{'verified':True,'files_verified':len(entries),
            'manifest_sha256':sha(dest/'derived_manifest.json'),'utc':now()})

def worker(j,pilot=False):
    if not pilot:release_check()
    started=time.monotonic()
    dest=B/('pilot' if pilot else 'results')/key(j);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():
        d=read_json(dest/'complete.json');assert d['protocol_sha256']==sha(B/'protocol.json')
        if not pilot:assert read_json(dest/'derived_archive_receipt.json')['verified']
        return
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    progress(dest,'validate_archive',job=key(j))
    source=Source(j)
    before=source.snapshot()
    assert shutil.disk_usage(B).free>C['reserve_free_GiB']*1024**3
    progress(dest,'verify_source_SHA256',job=key(j),xtc_GiB=j['production_xtc_bytes']/1024**3)
    source.verify_hashes(full=not pilot)
    write(dest/'input_validation.json',{'passed':True,'job':j,'source_stats':before,'protocol_checks':source.protocol_checks,
         'source_full_SHA256_verified':not pilot,'utc':now()})
    end=1000 if pilot else 100000
    info=engine.analyze(source,dest,end)
    assert source.snapshot()==before,'Source files changed during analysis'
    write(dest/'restart_energy_diagnostics.json',{'boundaries':source.energy_join_diagnostics,
          'interpretation':'Recorded endpoint differences; positional continuity is tested separately. No physical discontinuity inference from these diagnostics alone.'})
    if not pilot:
        assert source.last_stream['frames']==200001
        assert source.last_stream['segments'][0]['first_ps']==0
        assert source.last_stream['segments'][-1]['last_ps']==100000
        if j['kind']=='continuation':assert len(source.last_stream['duplicates'])==len(source.xtcs)-1
        progress(dest,'verify_derived_outputs')
        publish(dest)
    info.update(job=j,pilot=pilot,end_ps=end,protocol_sha256=sha(B/'protocol.json'),
                analysis_manifest_sha256=sha(B/'analysis_manifest.json'),
                frame_stream=source.last_stream,source_full_sha256_verified=not pilot,raw_unchanged=True,
                elapsed_seconds=time.monotonic()-started,completed_utc=now())
    write(dest/'complete.json',info)
    progress(dest,'complete',elapsed_seconds=info['elapsed_seconds'])
    print(json.dumps({'job':key(j),'complete':True,'pilot':pilot,'elapsed_seconds':info['elapsed_seconds']}),flush=True)

def summarize():
    rows=[];fits=[];states=[];durations=[]
    for j in jobs():
        dest=B/'results'/key(j);state='queued';extra={}
        if (dest/'complete.json').exists():
            d=read_json(dest/'complete.json');assert not d['pilot'] and d['end_ps']==100000
            receipt=read_json(dest/'derived_archive_receipt.json');assert receipt['verified']
            state='completed';durations.append(d['elapsed_seconds'])
            a=pd.read_csv(dest/'conductivity_by_definition.csv');f=pd.read_csv(dest/'transport_fits.csv')
            for frame in [a,f]:
                for col in ['study','slot_id','packing','trajectory_id']:frame[col]=j[col]
                frame['target_S_cm']=j['scientific_job'].get('target_S_cm',np.nan)
            rows.append(a);fits.append(f)
            extra={'elapsed_minutes':d['elapsed_seconds']/60}
        elif (dest/'failure.json').exists():state='needs_review'
        elif (dest/'progress.json').exists():
            pp=read_json(dest/'progress.json');state=pp['stage'];extra=pp
        states.append({'study':j['study'],'slot_id':j['slot_id'],'packing':j['packing'],'state':state,**extra})
    if rows:
        allrows=pd.concat(rows,ignore_index=True);allrows.to_csv(B/'replica_results.csv',index=False)
        pd.concat(fits,ignore_index=True).to_csv(B/'transport_fits_all.csv',index=False)
        grouped=allrows.groupby(['study','slot_id','method','association','anion_marker'],dropna=False)
        grouped.agg(n_packings=('packing','nunique'),mean_cNE0_S_cm=('sigma_cNE0_signed_S_cm','mean'),
                    sd_cNE0_S_cm=('sigma_cNE0_signed_S_cm','std'),mean_NE_S_cm=('sigma_NE_signed_S_cm','mean'),
                    sd_NE_S_cm=('sigma_NE_signed_S_cm','std')).reset_index().to_csv(B/'candidate_results.csv',index=False)
    pd.DataFrame(states).to_csv(B/'analysis_status.csv',index=False)
    bystudy={}
    for study in ['PEO','P5','uniform']:
        ss=[x for x in states if x['study']==study]
        bystudy[study]={'total':len(ss),'completed':sum(x['state']=='completed' for x in ss),
                        'needs_review':sum(x['state']=='needs_review' for x in ss)}
    write(B/'summary.json',{'updated_utc':now(),'total':len(states),'completed':len(rows),'studies':bystudy,
          'complete_durations_minutes':[d/60 for d in durations],
          'inference':'Descriptive diagnostics; signed fits retained, no automatic convergence or significance claim'})

def run_one(j):
    dest=B/'results'/key(j);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return key(j),0
    with (dest/'worker.log').open('a',encoding='utf8') as log:
        p=subprocess.run([sys.executable,'-X','utf8','-u',__file__,'worker',j['study'],j['slot_id'],str(j['packing'])],
                         stdout=log,stderr=subprocess.STDOUT,cwd=B)
    if p.returncode:write(dest/'failure.json',{'job':key(j),'returncode':p.returncode,'utc':now(),'raw_preserved':True})
    return key(j),p.returncode

def queue():
    import msvcrt
    release_check()
    with (B/'queue.lock').open('a') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        write(B/'queue_status.json',{'state':'running','pid':os.getpid(),'workers':C['analysis_workers'],'started_utc':now()})
        summarize()
        with concurrent.futures.ThreadPoolExecutor(max_workers=C['analysis_workers']) as pool:
            futures={pool.submit(run_one,j):j for j in jobs()}
            for future in concurrent.futures.as_completed(futures):
                j=futures[future]
                try:print('WORKER_RESULT',future.result(),flush=True)
                except Exception:
                    write(B/'results'/key(j)/'failure.json',{'job':key(j),'traceback':traceback.format_exc(),'utc':now(),'raw_preserved':True})
                summarize()
        write(B/'queue_status.json',{'state':'finished','pid':os.getpid(),'updated_utc':now()})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['inventory','pilot','worker','queue','summary'])
    ap.add_argument('study',nargs='?');ap.add_argument('slot',nargs='?');ap.add_argument('packing',nargs='?',type=int)
    args=ap.parse_args()
    if args.mode=='inventory':inventory()
    elif args.mode=='queue':queue()
    elif args.mode=='summary':summarize()
    else:
        j=next(j for j in jobs() if j['study']==args.study and j['slot_id']==args.slot and j['packing']==args.packing)
        worker(j,pilot=args.mode=='pilot')
