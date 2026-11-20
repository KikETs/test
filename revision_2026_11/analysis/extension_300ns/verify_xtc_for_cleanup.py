"""Pre-deletion check for the extension trajectories (extend.part*.xtc only). Deletes nothing.
For each job: archive receipt verified, xtc listed as copied_verified, server file size and SHA-256 equal to the
receipt, NAS copy present at the destination with the same size. Writes cleanup_check.json and prints a table."""
import hashlib, json
from pathlib import Path

BASE = Path.home() / 'research' / 'iscience_extension_300ns_20261113'
rows = []
for jd in sorted((BASE / 'jobs').iterdir()):
    rec_p = jd / 'archive_receipt.json'
    for x in sorted(jd.glob('extend.part*.xtc')):
        r = {'job': jd.name, 'file': x.name, 'server_bytes': x.stat().st_size}
        try:
            rec = json.loads(rec_p.read_text())
            ent = next(f for f in rec['files'] if f['relative'] == x.name)
            r['receipt_verified'] = bool(rec.get('verified')) and rec['results'].get(x.name) == 'copied_verified'
            r['receipt_bytes'] = ent['bytes']
            h = hashlib.sha256()
            with open(x, 'rb') as f:
                for b in iter(lambda: f.read(1 << 24), b''):
                    h.update(b)
            r['sha_match'] = h.hexdigest() == ent['sha256']
            nas = Path(rec['destination']) / x.name
            r['nas_path'] = str(nas)
            r['nas_bytes'] = nas.stat().st_size if nas.exists() else None
            r['ok'] = r['receipt_verified'] and r['sha_match'] and r['server_bytes'] == ent['bytes'] == r['nas_bytes']
        except Exception as e:
            r['error'] = repr(e)[:200]; r['ok'] = False
        rows.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
summary = {'files': len(rows), 'ok': sum(r['ok'] for r in rows), 'total_bytes': sum(r['server_bytes'] for r in rows),
           'ok_bytes': sum(r['server_bytes'] for r in rows if r['ok'])}
(BASE / 'cleanup_check.json').write_text(json.dumps({'summary': summary, 'rows': rows}, ensure_ascii=False, indent=1))
print('SUMMARY', json.dumps(summary))
