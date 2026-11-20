import json
d = json.load(open('cleanup_check.json', encoding='utf-8'))
for r in d['rows']:
    status = 'OK' if r['ok'] else 'NOT OK'
    extra = '' if r['ok'] else {k: r.get(k) for k in ('receipt_verified', 'sha_match', 'server_bytes', 'receipt_bytes', 'nas_bytes', 'nas_path', 'error')}
    print(f"{r['job']:<20} {r['file']:<22} {r['server_bytes'] / 1e9:6.1f} GB  {status} {extra}")
print(d['summary'])
