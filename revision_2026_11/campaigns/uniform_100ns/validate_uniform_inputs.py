"""Compile each final production input and verify all 40 exact continuation sources."""
import json
from collections import Counter
from pathlib import Path
from audit_sources import GMX,dump,sha,single_float
from prepare_campaign import checked_grompp,topology_section,verify_prepared,require,write_json
from uniform_support import validate_tpr

BASE=Path(__file__).resolve().parents[1]


def main():
    inventory=json.loads((BASE/'prepared_inventory.json').read_text())
    audit=json.loads((BASE/'qa/source_audit_60.json').read_text())
    source={r['trajectory_id']:r for r in audit['candidates']}
    results=[]
    for job in inventory['jobs']:
        tid=job['trajectory_id'];packing=job['packing']
        root=BASE/'campaign'/f'Traj_{tid}'/f'packing_{packing:02d}'
        record=verify_prepared(root)
        require(sha(root/'prepared.json')==job['prepared_sha256'],'Prepared record changed')
        raw=Path(source[tid]['raw_root']);original=raw/'md/production/production.tpr'
        require(sha(original)==source[tid]['source_sha256']['md/production/production.tpr'],'Original TPR changed')
        if job['kind']=='continuation':
            original_report=validate_tpr(original,50000)
            report=validate_tpr(root/'inputs/continuation_until_100ns.tpr',100000)
            require(single_float(dump('-cp',root/'inputs/original_50ns.cpt'),'t')==50000,'Wrong continuation start')
        else:
            folder=BASE/'qa/preflight'/f'{tid}_{packing}';folder.mkdir(parents=True)
            tpr=folder/'production.tpr'
            args=[GMX,'grompp','-f',root/'mdp/production.mdp','-c',raw/'md/production/production.gro',
                  '-t',raw/'md/production/production.cpt','-p',root/'topology/topol.top',
                  '-o',tpr,'-po',folder/'mdout.mdp']
            checked_grompp(args,folder,folder/'grompp.log',original)
            report=validate_tpr(tpr,100000)
            text=dump('-s',tpr)
            require(single_float(text,'tinit')==single_float(text,'init-step')==0,'Production clock not reset')
            require(topology_section(text)==topology_section(dump('-s',original)),'Topology differs')
            if job['kind']=='reconditioned_original':
                require(record['original_production_excluded_from_new_100ns'] is True,'Legacy segment included in restart')
        results.append({'trajectory_id':tid,'packing':packing,'kind':job['kind'],**report})
        print('validated',tid,packing,flush=True)
    write_json(BASE/'qa/all_input_validation.json',{'passed':True,'count':len(results),
               'kind_counts':dict(Counter(j['kind'] for j in inventory['jobs'])),
               'scope':'Compiled protocol/topology and immutable inputs; preflight source coordinates are never used for independent packing dynamics.',
               'results':results})
    print('PASS 180 compiled inputs')

if __name__=='__main__':main()
