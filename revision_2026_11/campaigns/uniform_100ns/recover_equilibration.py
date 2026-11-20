"""Resume one explicitly reviewed packing after a validated preparatory NPT repair."""
import argparse,fcntl,json,os,subprocess,sys,traceback
from pathlib import Path
import run_campaign_job as run
from prepare_campaign import EQ_ORDER,verify_prepared,require,write_json,fields,gro,command
from uniform_support import verify_assignment
from audit_sources import sha

BASE=Path(__file__).resolve().parents[1]


def verify_plan(tid,packing):
    require((tid,packing)==(910009,3),'Recovery is scoped to Traj_910009 packing 3')
    root=run.job_root(tid,packing)
    jobs=json.loads((BASE/'campaign_manifest.json').read_text())['jobs']
    job=next(j for j in jobs if j['trajectory_id']==tid and j['packing']==packing)
    verify_assignment(job)
    record=verify_prepared(root)
    require(sha(root/'prepared.json')==job['prepared_sha256'],'Prepared record changed')
    plan_path=root/'qa/recovery_20261028/recovery_plan.json'
    gate=json.loads((BASE/'qa/release_gate.json').read_text())
    key='Traj_%d/packing_%02d'%(tid,packing)
    require(gate.get('reviewed_recoveries',{}).get(key)==sha(plan_path),'Recovery plan not pinned')
    plan=json.loads(plan_path.read_text())
    require(plan['manifest_sha256']==sha(BASE/'campaign_manifest.json'),'Recovery manifest changed')
    require(plan['trajectory_id']==tid and plan['packing']==packing,'Recovery identity differs')
    require(plan['resume_after_stage']=='npt01_p50' and plan['preparatory_nstlist']==1,'Recovery scope differs')
    require(plan['production_protocol_unchanged'] is True,'Production protocol must remain unchanged')
    for name,digest in plan['required_files_sha256'].items():
        p=root/name
        require(root.resolve() in p.resolve().parents and sha(p)==digest,'Recovery input changed: '+name)
    folder=root/'md/recovery_npt01_p50'
    validation=json.loads((folder/'full_stage_validation.json').read_text())
    require(validation['passed'] and validation['end_time_ps']==100 and validation['dt_ps']==.001,
            'Full preparatory stage validation missing')
    run.finish_stage(folder,'probe',100)
    run.check_log(folder/'probe.log');gro(folder/'probe.gro')
    return root,record,plan


def run_preparatory(root,folder,stage,tpr):
    """Keep the TPR physics, with a pair list rebuilt every step during recovery equilibration."""
    require(not (folder/'mdrun.log').exists(),'Existing stage output requires review')
    cmd=[run.GMX,'mdrun','-s',str(tpr),'-deffnm',stage,'-ntmpi','1','-ntomp',run.THREADS,
         '-pin','on','-cpt','5','-nb','gpu','-pme','gpu','-bonded','cpu','-update','cpu',
         '-gpu_id','0','-nstlist','1']
    with (folder/'mdrun.log').open('x') as out:
        p=subprocess.Popen(cmd,cwd=folder,stdout=out,stderr=subprocess.STDOUT,
                           env={**os.environ,'OMP_NUM_THREADS':run.THREADS})
        run.state(root,'running',worker_pid=os.getpid(),mdrun_pid=p.pid,stage=stage,command=cmd,
                  reviewed_recovery=True,preparatory_neighbor_search_steps=1)
        rc=p.wait()
    require(rc==0,'Recovery equilibration failed: '+stage)
    run.check_log(folder/'mdrun.log')
    for log in folder.glob(stage+'*.log'):run.check_log(log)
    output=folder/(stage+'.gro');gro(output)
    return output


def run_recovery(tid,packing):
    root,record,plan=verify_plan(tid,packing)
    require(json.loads((root/'status.json').read_text())['state']=='ready_for_recovery','Recovery is not ready')
    with (BASE/'gpu_worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.state(root,'starting',worker_pid=os.getpid(),reviewed_recovery=True)
        try:
            folder=root/'md/recovery_npt01_p50'
            coords=folder/'probe.gro';previous=folder/'probe.cpt'
            for stage in EQ_ORDER[EQ_ORDER.index('npt01_p50')+1:]:
                folder,tpr=run.compile_stage(root,stage,coords,previous)
                coords=run_preparatory(root,folder,stage,tpr)
                f=fields((root/'mdp'/(stage+'.mdp')).read_text())
                run.finish_stage(folder,stage,float(f['dt'])*int(f['nsteps']))
                previous=folder/(stage+'.cpt')
                if stage=='npt19_p1':
                    dens=root/'md/densfix';dens.mkdir()
                    lines,_=gro(coords);box=[float(x) for x in lines[-1].split()]
                    target=record['density_target_box_nm']
                    require(len(box)==len(target)==3 and max(target)-min(target)<1e-5,'Unexpected density target box')
                    scale=target[0]/(box[0]*box[1]*box[2])**(1/3)
                    require(.5<scale<2.0,'Large density correction requires review')
                    scaled=dens/'densfix.gro'
                    command([run.GMX,'editconf','-f',coords,'-o',scaled,'-scale']+['%.8f'%scale]*3,dens,dens/'editconf.log')
                    write_json(dens/'density_adjustment.json',{'target_box_nm':target,'previous_box_nm':box,'scale':scale})
                    folder,tpr=run.compile_stage(root,'em2',scaled)
                    coords=run.run_mdrun(root,folder,'em2',tpr,em=True)
                    run.finish_stage(folder,'em2');previous=None
            run.equilibrium_checks(root,record)
            folder,tpr=run.compile_stage(root,'production',coords,previous)
            # The established 1 fs / v-rescale / tau-t 5 ps production path is unchanged.
            run.run_mdrun(root,folder,'production',tpr)
            run.finish_stage(folder,'production',100000)
            run.check_xtc(folder/'production.xtc',0,100000,root/'qa/production_xtc_check.log')
            write_json(root/'qa/recovery_20261028/completion.json',{'passed':True,'utc':run.now(),
                       'final_time_ps':100000,'production_protocol_unchanged':True})
            run.make_archive_manifest(root,record)
        except BaseException as exc:
            run.state(root,'failed_requires_review',worker_pid=os.getpid(),error=str(exc),
                      traceback=traceback.format_exc(),outputs_retained=True,reviewed_recovery=True)
            raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['start','run','check'])
    parser.add_argument('--id',type=int,required=True);parser.add_argument('--packing',type=int,required=True)
    args=parser.parse_args()
    if args.action=='run':run_recovery(args.id,args.packing);return
    root,record,plan=verify_plan(args.id,args.packing)
    if args.action=='check':print(json.dumps({'passed':True,'trajectory_id':args.id,'packing':args.packing}));return
    require(json.loads((root/'status.json').read_text())['state']=='ready_for_recovery','Recovery is not queued')
    with (root/'recovery_worker.log').open('x') as out:
        p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'run','--id',str(args.id),
                            '--packing',str(args.packing)],cwd=BASE,stdin=subprocess.DEVNULL,
                           stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'worker_pid':p.pid}),flush=True)


if __name__=='__main__':main()
