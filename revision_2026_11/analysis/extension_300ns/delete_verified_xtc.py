"""Delete the extension extend.part*.xtc files that passed cleanup_check.json (receipt verified as copied_verified or
existing_verified, server SHA-256 equal to the receipt, NAS copy present with the same size). Re-checks size and
NAS presence immediately before each deletion; deletes nothing else. Writes cleanup_deleted.json."""
import json, os
from datetime import datetime
from pathlib import Path

BASE = Path.home() / 'research' / 'iscience_extension_300ns_20261113'
chk = json.loads((BASE / 'cleanup_check.json').read_text())
out = []
for r in chk['rows']:
    p = BASE / 'jobs' / r['job'] / r['file']
    rec = json.loads((BASE / 'jobs' / r['job'] / 'archive_receipt.json').read_text())
    status = rec['results'].get(r['file'])
    nas = Path(r['nas_path'])
    ok = (rec.get('verified') and status in ('copied_verified', 'existing_verified') and r['sha_match']
          and p.exists() and p.stat().st_size == r['receipt_bytes'] and nas.exists() and nas.stat().st_size == r['receipt_bytes']
          and p.name.startswith('extend.part') and p.suffix == '.xtc')
    if ok:
        os.remove(p)
    out.append({'path': str(p), 'bytes': r['receipt_bytes'], 'deleted': bool(ok), 'nas_copy': str(nas), 'receipt_status': status})
    print(('deleted ' if ok else 'KEPT    ') + str(p), flush=True)
summary = {'deleted': sum(o['deleted'] for o in out), 'kept': sum(not o['deleted'] for o in out),
           'freed_bytes': sum(o['bytes'] for o in out if o['deleted']), 'when': datetime.now().isoformat(timespec='seconds')}
(BASE / 'cleanup_deleted.json').write_text(json.dumps({'summary': summary, 'files': out}, ensure_ascii=False, indent=1))
print('SUMMARY', json.dumps(summary))
