"""Persist every raw draw, apply shared validation, rank and freeze prospective MD slots."""
from p4_models import *
from prepare_library import eligible
from train_p4 import verify_release
import pandas as pd,time,gc
from rdkit import RDLogger
from utils.generate_TransCVAE import generate_batch_sequence
RDLogger.DisableLog('rdApp.*')

def generated_record(seq,arm,seed,draw,known):
    import selfies_psmiles as sfp
    id2tok={v:k for k,v in DS.vocab.items()};tokens=[id2tok[int(i)] for i in seq]
    ended='[EOS]' in tokens
    if ended:tokens=tokens[:tokens.index('[EOS]')]
    tokens=[t for t in tokens if t not in ['[SOS]','[PAD]']]
    rec={'arm':arm,'model_seed':seed,'draw':draw,'token_string':''.join(tokens),'terminated':ended,'accepted':False}
    try:
        require(ended,'no_EOS_within_budget')
        decoded=sfp.decoder_psmiles(rec['token_string'],psmiles=True);rec['decoded']=decoded
        c=chemistry(decoded);rec.update(c);ok,reason=eligible(c)
        rec.update(md_chemistry_eligible=ok,novel=c['periodic_key'] not in known)
        rec['accepted']=ok and rec['novel'];rec['reason']=reason if not ok else ('' if rec['novel'] else 'training_structure')
    except Exception as e:rec['reason']=str(e)
    return rec

def generate():
    verify_release();lib=json.loads((BASE/'qa/library_preparation.json').read_text());require(lib['passed'],'Library preparation incomplete')
    require(sha(BASE/'prepared/library_audit.jsonl')==lib['library_audit_sha256'],'Library audit changed')
    require(sha(BASE/'prepared/novelty_keys.json')==lib['novelty_keys_sha256'],'Novelty reference changed')
    known=set(json.loads((BASE/'prepared/novelty_keys.json').read_text()));dest=BASE/'generation';dest.mkdir(exist_ok=True)
    n=PROTO['generation']['raw_per_model_seed_per_arm'];batchsize=PROTO['generation']['batch_size']
    receipts=[]
    for arm in PROTO['generation']['arms']:
        mode='unconditional' if arm=='unconditional' else 'conditional'
        for seed in PROTO['model_seeds']:
            folder=BASE/'training'/(mode+'_'+str(seed));record=json.loads((folder/'complete.json').read_text())
            require(record['epochs']==PROTO['epochs'] and sha(folder/'final.pt')==record['checkpoint_sha256'],'Incomplete training')
            path=dest/(arm+'_'+str(seed)+'.jsonl');done=path.with_suffix('.complete.json')
            if done.exists():
                receipt=json.loads(done.read_text());require(receipt['raw_draws']==n and sha(path)==receipt['sha256'],'Generation output changed');receipts.append(receipt);continue
            require(not path.exists(),'Partial generation retained; review before restart')
            model,prior,_=make_models(mode,seed,'cuda');c=torch.load(folder/'final.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(c['model']);prior.load_state_dict(c['prior']);model.eval();prior.eval();started=time.monotonic()
            # Identical seed schedule and raw budget for LT, TT, and the no-condition arm.
            torch.manual_seed(seed+100000);torch.cuda.manual_seed_all(seed+100000)
            with path.open('x') as f,torch.inference_mode():
                for start in range(0,n,batchsize):
                    count=min(batchsize,n-start)
                    if mode=='conditional':mu,lv=prior(torch.full((count,1),PROTO['targets_c'][arm],device='cuda'))
                    else:mu,lv=prior(count)
                    z=mu+torch.exp(.5*lv)*torch.randn_like(mu)
                    seq=generate_batch_sequence(model,z,max_length=DS.max_len,start_token=DS.vocab['[SOS]'],end_token=DS.vocab['[EOS]'],pad_token=DS.vocab['[PAD]'],temperature=1.,top_p=.95,device='cuda')
                    for i,s in enumerate(seq):f.write(json.dumps(generated_record(s,arm,seed,start+i,known),ensure_ascii=False)+'\n')
                    if start%2048==0:print(json.dumps({'stage':'generation','arm':arm,'seed':seed,'draws':start+count,'raw_budget':n}),flush=True)
            receipt={'arm':arm,'seed':seed,'raw_draws':n,'sha256':sha(path),'checkpoint_sha256':record['checkpoint_sha256'],'elapsed_seconds':time.monotonic()-started}
            write_json(done,receipt);receipts.append(receipt);del model,prior;gc.collect();torch.cuda.empty_cache()
    write_json(BASE/'qa/generation_complete.json',{'passed':True,'runs':receipts})

def rank():
    from sentence_transformers import SentenceTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    # One common predictor, fixed before inspecting prospective MD outcomes.
    train=pd.read_csv(BASE/'inputs/surrogate_training.csv');x=np.load(BASE/'inputs/surrogate_embeddings.npy').astype(float)
    require(x.shape[0]==len(train)==6270 and np.isfinite(x).all(),'Surrogate matrix invalid')
    model=SentenceTransformer('xushijie/polyBERT',revision='e7dce434fb3eff37905dc114008660e5479ca9a8',device='cuda')
    anchors=np.array([0,1,2,17,101,999,3000,6269]);check=model.encode(train.iloc[anchors].PSMILES.tolist(),batch_size=8,normalize_embeddings=False)
    err=float(np.max(np.abs(check-x[anchors])));require(err<1e-5,'PolyBERT anchor alignment differs')
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=1.));ridge.fit(x,train.log10_cond.to_numpy(float))
    pools={a:{} for a in ['LT','TT','unconditional','library']};rawcounts={a:0 for a in pools}
    paths=sorted((BASE/'generation').glob('*.jsonl'))+[BASE/'prepared/library_audit.jsonl']
    for path in paths:
        for line in path.open():
            r=json.loads(line);arm=r['arm'];rawcounts[arm]+=1
            if r['accepted']:pools[arm].setdefault(r['periodic_key'],r)
    require(all(rawcounts[a]==PROTO['generation']['raw_per_model_seed_per_arm']*len(PROTO['model_seeds']) for a in ['LT','TT','unconditional']),'Unequal raw generation budgets')
    require(rawcounts['library']==51200,'Library sample differs')
    union={k:r for pool in pools.values() for k,r in pool.items()};keys=sorted(union)
    emb=model.encode([union[k]['PSMILES'] for k in keys],batch_size=64,show_progress_bar=True,normalize_embeddings=False)
    scores=dict(zip(keys,ridge.predict(emb.astype(float))));out=BASE/'selection';out.mkdir(exist_ok=True);selected=[]
    for arm,pool in pools.items():
        rows=[{'arm':arm,'periodic_key':k,'PSMILES':r['PSMILES'],'pred_log10_S_cm':float(scores[k]),'model_seed':r.get('model_seed'),
               'draw':r['draw'],'source_row':r.get('source_row')} for k,r in pool.items()]
        rows.sort(key=lambda r:(-r['pred_log10_S_cm'],r['periodic_key']));require(len(rows)>=6,'Fewer than six eligible candidates: '+arm)
        pd.DataFrame(rows).to_csv(out/(arm+'_ranked.csv'),index=False)
        for i,r in enumerate(rows[:6],1):selected.append({'slot_id':arm+'_%02d'%i,'rank':i,**r})
    pd.DataFrame(selected).to_csv(out/'candidate_slots_24.csv',index=False)
    jobs=[]
    for i,r in enumerate(selected):
        for packing in (1,2,3):jobs.append({'slot_id':r['slot_id'],'packing':packing,'packmol_seed':702610000+i*10+packing,'velocity_seed':802610000+i*10+packing,'production_seed':902610000+i*10+packing,'production_ns':100,'PSMILES':r['PSMILES'],'periodic_key':r['periodic_key'],'state':'requires_topology_and_composition_validation'})
    require(len(jobs)==72 and len({j['packmol_seed'] for j in jobs})==72,'Packing seed collision')
    write_json(out/'md_slots_72.json',jobs)
    write_json(BASE/'qa/selection_complete.json',{'passed':True,'candidate_slots':24,'unique_polymers':len({r['periodic_key'] for r in selected}),
        'prospective_trajectory_slots':72,'raw_counts':rawcounts,'accepted_unique_per_arm':{a:len(p) for a,p in pools.items()},
        'polybert_anchor_max_abs_error':err,'selection_sha256':sha(out/'candidate_slots_24.csv'),'no_MD_outcomes_used':True,
        'next_stage':'Validate topology, composition, independent packing and compiled MD inputs before production.'})

if __name__=='__main__':generate();rank()
