"""Check the actual last 10 ns of each of the 40 retained production segments."""
import json
from pathlib import Path
import re
import subprocess
import numpy as np
from audit_sources import sha
from prepare_campaign import require,write_json

BASE=Path(__file__).resolve().parents[1]
audit=json.loads((BASE/'qa/source_audit_60.json').read_text())
eligible={r['trajectory_id'] for r in json.loads((BASE/'qa/continuation_eligibility.json').read_text()) if r['action']=='continue_50_to_100'}
results=[]
for row in audit['candidates']:
    tid=row['trajectory_id']
    if tid not in eligible:continue
    source=Path(row['raw_root'])/'md/production/production.edr'
    folder=BASE/'qa/continuation_thermal_history'/str(tid);folder.mkdir(parents=True)
    xvg=folder/'energy.xvg'
    p=subprocess.run(['/usr/local/gromacs/bin/gmx','energy','-f',str(source),'-o',str(xvg),'-b','40000','-e','50000'],
                     input='Temperature\nPotential\n0\n',text=True,capture_output=True,timeout=120)
    (folder/'energy.log').write_text(p.stdout+'\n'+p.stderr)
    require(p.returncode==0,'Cannot read original energy file')
    text=xvg.read_text();legends={int(i):n for i,n in re.findall(r'@ s(\d+) legend "([^"]+)"',text)}
    data=np.array([[float(x) for x in l.split()] for l in text.splitlines() if l and l[0] not in '#@'])
    require(len(data)>=500 and np.isfinite(data).all() and abs(data[0,0]-40000)<.01 and abs(data[-1,0]-50000)<.01,'Incomplete original energy time window')
    temp=data[:,1+next(i for i,n in legends.items() if n=='Temperature')]
    pot=data[:,1+next(i for i,n in legends.items() if n=='Potential')]
    split=len(data)//2;tdiff=abs(temp[:split].mean()-temp[split:].mean());ushift=abs(pot[:split].mean()-pot[split:].mean())/row['initial_natoms']
    passed=bool(abs(temp.mean()-353)<.02*353 and tdiff<.02*353 and ushift<.5)
    result={'trajectory_id':tid,'source_edr_sha256':sha(source),'time_window_ps':[40000,50000],
            'temperature_mean_K':float(temp.mean()),'temperature_half_difference_K':float(tdiff),
            'potential_half_shift_per_atom':float(ushift),'passed':passed}
    results.append(result);print('checked retained history',tid,passed,flush=True)
require(len(results)==40 and all(r['passed'] for r in results),'Retained thermal history requires review')
write_json(BASE/'qa/continuation_thermal_validation.json',{'passed':True,'count':40,'results':results,
           'scope':'Source temperature and energy stability; not a diffusion-convergence test.'})
