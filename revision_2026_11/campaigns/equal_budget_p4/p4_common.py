from pathlib import Path
import os,sys,json,hashlib
BASE=Path(__file__).resolve().parents[1]
SOURCE=BASE/'source'
sys.path[:0]=[str(SOURCE/'vendor/unpacked'),str(SOURCE/'vendor/psmiles_local'),
             str(SOURCE/'MY_PAPER_RELATED/MODELS'),str(SOURCE/'MY_PAPER_RELATED/selfies-psmiles')]
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def chemistry(s):
    """Use a fixed periodic canonicalizer, then require exact encoded repeat-unit graphs."""
    from rdkit import Chem
    from psmiles import PolymerSmiles
    import selfies_psmiles as sfp
    m=Chem.MolFromSmiles(str(s));require(m is not None,'parse')
    ends=[a for a in m.GetAtoms() if a.GetAtomicNum()==0]
    require(len(ends)==2 and all(a.GetDegree()==1 for a in ends),'terminal_endpoints')
    require(len(Chem.GetMolFrags(m))==1,'connected')
    can=PolymerSmiles(str(s)).canonicalize.psmiles
    c=Chem.MolFromSmiles(can);require(c is not None,'canonical_parse')
    ce=[a for a in c.GetAtoms() if a.GetAtomicNum()==0]
    require(len(ce)==2 and all(a.GetDegree()==1 for a in ce) and len(Chem.GetMolFrags(c))==1,'canonical_endpoints')
    # Idempotence checks the pinned periodic representative; round-trip checks its full graph.
    can2=PolymerSmiles(can).canonicalize.psmiles
    key=Chem.MolToSmiles(c,canonical=True,isomericSmiles=True)
    require(Chem.MolToSmiles(Chem.MolFromSmiles(can2),True)==key,'periodic_idempotence')
    tokens=sfp.encoder_psmiles(can,strict=False)
    dec=sfp.decoder_psmiles(tokens,psmiles=True)
    d=Chem.MolFromSmiles(dec);require(d is not None,'decoded_parse')
    require(Chem.MolToSmiles(d,canonical=True,isomericSmiles=True)==key,'roundtrip_graph')
    return {'PSMILES':can,'periodic_key':key,'tokens':list(sfp.split_selfies(tokens))}

def check_inputs():
    gate=json.loads((BASE/'qa/preparation_gate.json').read_text())
    require(gate['passed'],'P4 preparation gate failed')
    for name,h in gate['sha256'].items():require(sha(BASE/name)==h,'P4 input changed: '+name)
    return gate
