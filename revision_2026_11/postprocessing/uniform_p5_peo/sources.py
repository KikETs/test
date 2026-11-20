"""Read-only native-frame stream with strict restart boundary verification."""
from pathlib import Path
from contextlib import contextmanager
import json, re, hashlib
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def read_json(p):return json.loads(Path(p).read_text(encoding='utf8'))

def parameters(p):
    with Path(p).open(encoding='utf8',errors='replace') as f:s=f.read(45000)
    keys=['dt','tau-t','ref-t','tcoupl','pcoupl','nstxout-compressed','nsteps']
    result={}
    for k in keys:
        match=re.search(r'^\s*'+re.escape(k)+r'\s*[:=]\s*([^;\r\n]+)',s,re.M)
        if match:result[k]=match.group(1).strip()
    assert float(result['dt'])==.001,(str(p),result)
    assert result['tcoupl'].lower()=='v-rescale',(str(p),result)
    assert result['pcoupl'].lower()=='no',(str(p),result)
    assert all(float(v)==5 for v in result['tau-t'].split()),(str(p),result)
    assert all(float(v)==353 for v in result['ref-t'].split()),(str(p),result)
    assert int(result['nstxout-compressed'])==500,(str(p),result)
    return result

def boundary_check(previous,current):
    assert previous.x.shape==current.x.shape,'Restart atom count changed'
    assert np.allclose(previous.box,current.box,atol=1e-6,rtol=1e-6),'Restart box changed'
    length=np.diag(current.box).astype(float)
    delta=current.x.astype(float)-previous.x.astype(float)
    delta-=length*np.rint(delta/length)
    error=float(np.max(np.abs(delta)))
    assert error<=.0031, f'Restart duplicate coordinates differ by {error} nm'
    return error

class Source:
    def __init__(self,job):
        self.job=job;self.root=Path(job['source_root']);self.receipt=read_json(self.root/'archive_receipt.json')
        self.manifest=read_json(self.root/'archive_manifest.json')
        assert self.receipt.get('verified') is True
        assert sha(self.root/'archive_manifest.json')==self.receipt['archive_manifest_sha256']==job['archive_manifest_sha256']
        self.entries={e['relative']:e for e in self.manifest['files']}
        assert len(self.entries)==len(self.manifest['files'])
        self.kind=job['kind'];self.last_stream={}
        prepared=read_json(self.root/'prepared.json')
        if job['study']=='uniform':
            assert prepared['kind']==self.kind
            assert prepared['trajectory_id']==job['trajectory_id'] and prepared['packing']==job['packing']
        else:
            assert prepared['job']==job['scientific_job']
        if job['study']=='uniform':
            assert self.manifest['trajectory_id']==job['trajectory_id'] and self.manifest['packing']==job['packing']
            assert self.manifest['campaign_manifest_sha256']==job['campaign_manifest_sha256']
            assert prepared['protocol_id']=='uniform_1fs_vrescale_tau5_20261021'
        else:
            assert self.manifest['job']==job['scientific_job']
            assert self.manifest['manifest_sha256']==job['campaign_manifest_sha256']
            assert prepared['validation']['passed'] and prepared['validation']['salt_pairs']==100
            assert prepared['validation']['molality_basis']=='mixture'
        self.protocol_checks={}
        if self.kind=='continuation':
            xtcs=[e for e in self.entries if e.startswith('md/continuation/') and e.endswith('.xtc')]
            edrs=[e for e in self.entries if e.startswith('md/continuation/') and e.endswith('.edr')]
            gros=[e for e in self.entries if e.startswith('md/continuation/') and e.endswith('.gro')]
            assert xtcs and edrs and gros
            self.xtc_rel=['original_0_50ns/production.xtc']+sorted(xtcs)
            self.edr_rel=['original_0_50ns/production.edr']+sorted(edrs)
            self.gro_rel=sorted(gros)[-1]
            self.tpr_rel=['original_0_50ns/production.tpr','inputs/continuation_until_100ns.tpr']
            checkrels=['original_0_50ns/production.log']+[s[:-4]+'.log' for s in sorted(xtcs)]
            diff=read_json(self.root/'qa/continuation_tpr_diff.json')
            assert diff and all(all('nsteps' in line for line in pair) for pair in diff),'Unexpected TPR changes'
        else:
            self.xtc_rel=sorted(e for e in self.entries if e.startswith('md/production/') and e.endswith('.xtc'))
            self.edr_rel=sorted(e for e in self.entries if e.startswith('md/production/') and e.endswith('.edr'))
            self.gro_rel='md/production/production.gro';self.tpr_rel=['md/production/production.tpr']
            checkrels=['md/production/mdout.mdp']
            assert self.xtc_rel and self.edr_rel
        self.required=list(dict.fromkeys(self.xtc_rel+self.edr_rel+[self.gro_rel]+self.tpr_rel+checkrels+['prepared.json']))
        for rel in self.required:
            p=self.root/rel
            assert p.is_file() and p.stat().st_size==self.entries[rel]['bytes'],str(p)
            assert self.root.resolve() in p.resolve().parents,str(p)
        for rel in checkrels:
            assert sha(self.root/rel)==self.entries[rel]['sha256'],rel
            self.protocol_checks[rel]=parameters(self.root/rel)
        assert sha(self.root/'prepared.json')==self.entries['prepared.json']['sha256']
        self.gro=self.root/self.gro_rel
        self.xtcs=[self.root/r for r in self.xtc_rel]
        self.edrs=[self.root/r for r in self.edr_rel]

    def verify_hashes(self,full=True):
        names=self.required if full else [r for r in self.required if r not in self.xtc_rel]
        for rel in names:
            assert sha(self.root/rel)==self.entries[rel]['sha256'],'SHA256 mismatch: '+rel

    def snapshot(self):
        return {r:[(self.root/r).stat().st_size,(self.root/r).stat().st_mtime_ns] for r in self.required}

def stream_segments(source):
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile
    from types import SimpleNamespace
    count=0;previous=None;segments=[];duplicates=[]
    try:
        for path in source.xtcs:
            segment={'path':str(path),'accepted_frames':0}
            segments.append(segment)
            with XTCFile(str(path),'r') as tr:
                last=None
                for i,frame in enumerate(tr):
                    t=float(frame.time)
                    if i==0:
                        segment['first_ps']=t
                        if previous is not None and abs(t-previous.time)<1e-3:
                            err=boundary_check(previous,frame)
                            duplicates.append({'time_ps':t,'maximum_coordinate_difference_nm':err})
                            last=frame
                            continue
                    assert abs(t-count*.5)<1e-3, f'Missing/overlapping frame: expected {count*.5} ps, found {t} ps in {path}'
                    count+=1;segment['accepted_frames']+=1;segment['last_ps']=t
                    last=frame
                    yield frame
                assert last is not None,'Empty trajectory'
                previous=SimpleNamespace(time=float(last.time),x=last.x.copy(),box=last.box.copy())
    finally:
        source.last_stream={'frames':count,'segments':segments,'duplicates':duplicates}

@contextmanager
def open_frames(source):
    gen=stream_segments(source)
    try:yield gen
    finally:gen.close()

def thermodynamics(source,end_ps):
    import pyedr
    series=[];source.energy_join_diagnostics=[]
    for path in source.edrs:
        d=pyedr.edr_to_dict(str(path))
        a=np.column_stack([d[k] for k in ['Time','Temperature','Potential','Pressure']])
        assert np.isfinite(a).all()
        assert np.all(np.diff(a[:,0])>0),'Repeated EDR times inside segment'
        if series:
            assert a[0,0]>=series[-1][-1,0]-.001,'Overlapping energy segments'
            if abs(a[0,0]-series[-1][-1,0])<.001:
                # Restart energy evaluation can differ across executables/devices.
                # Preserve both values in the audit, and retain the original boundary
                # sample once in the merged series. Coordinate continuity is checked
                # independently on every atom by stream_segments.
                source.energy_join_diagnostics.append({'time_ps':float(a[0,0]),
                    'columns':['Temperature_K','Potential_kJ_mol','Pressure_bar'],
                    'original':series[-1][-1,1:].tolist(),'restart':a[0,1:].tolist(),
                    'restart_minus_original':(a[0,1:]-series[-1][-1,1:]).tolist(),
                    'selection':'Retain original boundary sample once; no continuity claim for energy values'})
                a=a[1:]
        series.append(a)
    a=np.concatenate(series)
    a=a[a[:,0]<=end_ps+.001]
    assert abs(a[0,0])<.001 and abs(a[-1,0]-end_ps)<1.01,'Incomplete energy span'
    return a
