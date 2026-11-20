"""Physics, ownership, and short equilibration gates for the uniform campaign."""
import json
import re
import subprocess
import socket
from pathlib import Path
import numpy as np
from audit_sources import dump, sha, single_float
from prepare_campaign import require, write_json

BASE = Path(__file__).resolve().parents[1]


def value(text, key):
    m = re.search(r'^\s*'+re.escape(key)+r'\s*[=:]\s*(.*?)\s*$', text, re.M|re.I)
    require(m is not None, 'Compiled parameter missing: '+key)
    return m[1].lower()


def validate_tpr(path, duration_ps=None):
    text=dump('-s',path)
    expected={'integrator':'md','tcoupl':'v-rescale','pcoupl':'no',
              'constraint-algorithm':'lincs','comm-mode':'linear','coulombtype':'pme',
              'cutoff-scheme':'verlet','pbc':'xyz','dispcorr':'enerpres','vdw-type':'cut-off'}
    numeric={'dt':.001,'tau-t':5,'ref-t':353,'lincs-iter':6,'lincs-order':12,
             'lincs-warnangle':20,'nstxout-compressed':500,'nsttcouple':100,
             'nstcomm':100,'nstlist':20,'rcoulomb':1,'rvdw':1,'fourierspacing':.14,
             'verlet-buffer-tolerance':.005,'pme-order':4,'ewald-rtol':1e-5}
    for k,v in expected.items():require(value(text,k)==v, 'Compiled protocol differs: '+k)
    for k,v in numeric.items():require(abs(float(value(text,k))-v)<1e-9, 'Compiled protocol differs: '+k)
    if duration_ps is not None:
        require(single_float(text,'nsteps')*single_float(text,'dt')==duration_ps,'Wrong TPR duration')
    return {'passed':True,'tpr_sha256':sha(path),'parameters':{**expected,**numeric}}


def effective_host(job):
    """Apply the separately pinned scheduling amendment without changing science inputs."""
    path=BASE/'assignment_amendment.json'
    if not path.exists():
        gate_path=BASE/'qa/release_gate.json'
        if gate_path.exists():
            require(not json.loads(gate_path.read_text()).get('assignment_amendment_sha256'), 'Assignment amendment missing')
        return job['assigned_host']
    gate=json.loads((BASE/'qa/release_gate.json').read_text())
    require(gate.get('assignment_amendment_sha256')==sha(path), 'Assignment amendment changed')
    amendment=json.loads(path.read_text())
    require(amendment['manifest_sha256']==sha(BASE/'campaign_manifest.json'), 'Assignment source manifest differs')
    key='Traj_%d/packing_%02d'%(job['trajectory_id'],job['packing'])
    owner=amendment['effective_owners'].get(key)
    require(owner in {'RTX-5090-7132','RTX-5070TI-HOME','RTX-4070SUPER'}, 'Job missing from amendment')
    return owner


def verify_assignment(job):
    config=json.loads((BASE/'node_config.json').read_text())
    gate=json.loads((BASE/'qa/release_gate.json').read_text())
    require(gate['passed'] and gate['manifest_sha256']==sha(BASE/'campaign_manifest.json'), 'Release gate missing/stale')
    require(gate['node_config_sha256']==sha(BASE/'node_config.json') and socket.gethostname()==config['hostname'],
            'Host configuration or actual hostname differs')
    require(effective_host(job)==config['host_id'], 'Job assigned to another host')
    require(job['kind']!='continuation' or config['host_id']=='RTX-5090-7132', 'Original continuation requires primary')
    for name,digest in gate['runtime_sha256'].items():
        require(sha(BASE/'scripts'/name)==digest, 'Runtime changed after validation: '+name)


def energy_gate(folder, stage, atoms, begin_ps, target=353):
    out=folder/'stability_energy.xvg'
    p=subprocess.run(['/usr/local/gromacs/bin/gmx','energy','-f',str(folder/(stage+'.edr')),
                     '-o',str(out),'-b',str(begin_ps)],input='Temperature\nPotential\n0\n',
                     text=True,capture_output=True,timeout=120)
    (folder/'stability_energy.log').write_text(p.stdout+'\n'+p.stderr)
    require(p.returncode==0,'Energy extraction failed')
    lines=out.read_text().splitlines()
    legends={int(i):name for i,name in re.findall(r'@ s(\d+) legend "([^"]+)"','\n'.join(lines))}
    data=np.array([[float(x) for x in l.split()] for l in lines if l and l[0] not in '#@'])
    require(len(data)>=50 and np.isfinite(data).all(),'Insufficient energy samples')
    t=data[:,1+next(i for i,n in legends.items() if n=='Temperature')]
    u=data[:,1+next(i for i,n in legends.items() if n=='Potential')]
    halves=np.array_split(np.arange(len(data)),2)
    tdiff=abs(t[halves[0]].mean()-t[halves[1]].mean())
    ushift=abs(u[halves[0]].mean()-u[halves[1]].mean())/atoms
    result={'samples':len(data),'begin_ps':float(data[0,0]),'end_ps':float(data[-1,0]),
            'temperature_mean_K':float(t.mean()),'temperature_std_K':float(t.std()),
            'temperature_half_difference_K':float(tdiff),'potential_half_shift_per_atom':float(ushift),
            'potential_mean_per_atom':float(u.mean()/atoms),
            'criteria':{'mean_temperature_relative_error_max':.02,'half_temperature_relative_difference_max':.02,
                        'potential_half_shift_per_atom_max':.5},
            'scope':'Short-run numerical and thermal stability only; transport convergence remains a production analysis.'}
    result['passed']=bool(abs(t.mean()-target)<=target*.02 and tdiff<=target*.02 and ushift<=.5)
    write_json(folder/'stability_validation.json',result)
    require(result['passed'],'Thermal/energy stability requires review')
    return result
