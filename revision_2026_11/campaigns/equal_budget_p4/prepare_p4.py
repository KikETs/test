"""Freeze audited full-data generator inputs and an outcome-blind library sample."""
from p4_common import *
import ast,time
import numpy as np
import pandas as pd
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

def main():
    require(not (BASE/'qa/preparation_gate.json').exists(),'Preparation already frozen')
    sources=json.loads((BASE/'qa/source_manifest.json').read_text())
    for name,record in sources.items():require(sha(BASE/name)==record['sha256'],'Source differs: '+name)
    df=pd.read_csv(SOURCE/'MY_PAPER_RELATED/MODELS/data/simulation-trajectory-aggregate_aligned.csv')
    require({'SMILES','CONDUCTIVITY','Trajectory ID'}<=set(df),'Generator columns missing')
    values=pd.to_numeric(df.CONDUCTIVITY).to_numpy(float)
    require(np.isfinite(values).all() and (values>0).all(),'Invalid conductivity labels')
    memo={};audit=[];accepted=[]
    for i,row in df.iterrows():
        s=str(row.SMILES)
        if s not in memo:
            try:memo[s]={'passed':True,**chemistry(s)}
            except Exception as e:memo[s]={'passed':False,'reason':str(e)}
        c=memo[s];audit.append({'source_row':i,'trajectory_id':int(row['Trajectory ID']),'SMILES':s,**c})
        if c['passed']:accepted.append({'source_row':i,'trajectory_id':int(row['Trajectory ID']),
                                     'conductivity':float(row.CONDUCTIVITY),**{k:c[k] for k in ['PSMILES','periodic_key','tokens']}})
    require(len(accepted)>0,'No valid common training records')
    out=BASE/'prepared';out.mkdir(exist_ok=True)
    write_json(out/'generator_audit.json',audit);write_json(out/'generator_records.json',accepted)
    vals=np.array([r['conductivity'] for r in accepted]);logs=np.log1p(vals)
    lo,hi=float(logs.min()),float(logs.max());scaled=(logs-lo)/(hi-lo)
    mean,std=float(scaled.mean()),float(scaled.std()+1e-8)
    vocab={t:i for i,t in enumerate(sorted({t for r in accepted for t in r['tokens']}|{'[SOS]','[EOS]','[PAD]'}))}
    maxlen=max(len(r['tokens']) for r in accepted)+1
    # Reuse published numerical settings, extracted as literals from the retained notebook.
    nb=json.loads((BASE/'inputs/train_TransCVAE.ipynb').read_text())
    cell=next(''.join(c['source']) for c in nb['cells'] if 'def get_loss_fn' in ''.join(c.get('source',[])))
    call=next(n for n in ast.walk(ast.parse(cell)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='ConditionalVAELoss')
    loss={k.arg:ast.literal_eval(k.value) for k in call.keywords if k.arg not in ['vocab_size','latent_dim']}
    proto={'study':'P4 matched conditioning ablation and equal MD selection budget','training_mode':'full-data prospective generation; no holdout performance claim',
           'training_rows':len(accepted),'excluded_training_rows':len(df)-len(accepted),'vocab':vocab,'max_len':maxlen,
           'normalization':{'mode':'log1p_minmax_zscore_full_training','log_min':lo,'log_max':hi,'scaled_mean':mean,'scaled_std':std},
           'targets_S_cm':{'LT':3.30e-5,'TT':7.52e-4},'targets_c':{k:float(((np.log1p(v)-lo)/(hi-lo)-mean)/std) for k,v in {'LT':3.30e-5,'TT':7.52e-4}.items()},
           'model_seeds':[2026102101,2026102102,2026102103],'epochs':1200,'batch_size':256,'d_model':256,'latent_dim':128,
           'base_lr':3e-4,'prior_lr':3e-5,'property_head_lr':1.5e-4,'adamw_weight_decay':.01,'loss_config':loss,
           'unconditional_ablation':'Remove scalar embedding and all scalar prior paths; learned condition-independent context and prior. Remove property regression and property contrastive objectives. Keep shared Transformer backbone and label-independent regularizers.',
           'prior_training':'Same minibatches, epochs and learning rates for both modes; 3 matched training seeds; final epoch checkpoint selected without MD outcomes.',
           'generation':{'raw_per_model_seed_per_arm':51200,'batch_size':128,'temperature':1.,'top_p':.95,'arms':['LT','TT','unconditional'],'retain_every_raw_draw':True},
           'library':{'source':'PI1M_v2.csv','sample_size':51200,'sample_seed':2026102140,'sampling':'uniform without replacement by raw source row','cost_reported_separately':True},
           'selection':{'candidates_per_arm':6,'arms':['LT','TT','unconditional','library'],'rule':'descending common PolyBERT-Ridge score after common chemistry and novelty gates; deterministic periodic-key tie break','novelty_reference':'union of generator and surrogate training structures','within_arm_deduplication':'pinned periodic canonical keys','cross_arm_overlap':'retain arm membership; report overlap; reuse MD only after full eligibility validation','md_outcome_used_for_selection':False},
           'MD':{'independent_packings_per_candidate':3,'production_ns':100,'dt_fs':1,'thermostat':'v-rescale','tau_t_ps':5,'temperature_K':353,'ensemble':'NVT'},
           'success':{'conductivity_threshold_S_cm':1e-4,'endpoint':'static cNE0 with HTP-MD-compatible analysis definition','statistical_unit':'candidate; three packings are nested repeats','unresolved_convergence':'retain candidate in denominator; report confirmed and possible yield bounds'},
           'scope':'72 prospective MD trajectory slots; sample size is an initial budget, not reviewer-specified or a power guarantee.'}
    library=pd.read_csv(BASE/'inputs/PI1M_v2.csv');require('SMILES' in library and len(library)>=51200,'Library input invalid')
    idx=np.random.default_rng(proto['library']['sample_seed']).choice(len(library),51200,replace=False)
    sample=library.iloc[idx].copy();sample.insert(0,'source_row',idx);sample.to_csv(out/'library_raw_sample.csv',index=False)
    write_json(BASE/'protocol.json',proto)
    tracked=['protocol.json','prepared/generator_audit.json','prepared/generator_records.json','prepared/library_raw_sample.csv','inputs/surrogate_training.csv','inputs/surrogate_embeddings.npy','qa/source_manifest.json']
    gate={'passed':True,'training_source_rows':len(df),'training_accepted':len(accepted),'training_excluded':len(df)-len(accepted),
          'periodic_groups':len({r['periodic_key'] for r in accepted}),'strict_roundtrip_graph_checked':True,'source_files_verified':len(sources),
          'library_raw_rows':51200,'source_to_row_mapping_retained':True,'sha256':{n:sha(BASE/n) for n in tracked}}
    write_json(BASE/'qa/preparation_gate.json',gate);print(json.dumps(gate),flush=True)

if __name__=='__main__':main()
