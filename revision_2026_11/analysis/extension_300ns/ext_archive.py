#!/usr/bin/env python3
"""Archive queue for the extension runs (same rules as the campaign archive_queue.py).

Runs as its own process next to `ext_queue.py run`:
  * only while the authorized SMB share is mounted (//<private-host>/AI팀_졸업자 on /mnt/iscience_archive, cifs)
    and the existing `동역학 결과` directory is visible -> never writes to the local disk by mistake;
  * per completed job: write archive_manifest.json (relative path, bytes, sha256) on the server,
    copy each file to <dest>/<name>.partial while hashing, fsync, reopen and re-hash, then rename;
  * write archive_receipt.json at the destination, reopen it, keep a copy on the server, mark the job archived;
  * jobs already copied by the earlier inline archiver are re-verified file by file against the server copy;
  * storage unavailable -> wait and retry; server files are never deleted.
"""
import fcntl, hashlib, json, os, time, traceback, datetime as dt
from pathlib import Path

BASE = Path(__file__).resolve().parent
MOUNT = Path('/mnt/iscience_archive'); SHARE = '//<private-host>/AI팀_졸업자'
ROOT = MOUNT / '김영규/동역학 결과'
DEST = ROOT / 'iScience_extension_300ns_20261113'
STATE = BASE / 'state'

def now(): return dt.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()
def write_json(p, obj):
    t = p.with_name(p.name + '.tmp')
    with open(t, 'w', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=1) + '\n'); f.flush(); os.fsync(f.fileno())
    t.replace(p)
def progress(**kw): write_json(BASE / 'archive_status.json', {**kw, 'pid': os.getpid(), 'updated': now()})
def jobs():
    out = []
    for line in (BASE / 'jobs.tsv').read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('#'): out.append(line.split('\t')[0])
    return out
def state(jid):
    p = STATE / f'{jid}.json'; return json.loads(p.read_text()) if p.exists() else {}
def set_state(jid, **kw):
    s = state(jid); s.update(kw, updated=now()); write_json(STATE / f'{jid}.json', s)

class StorageUnavailable(OSError): pass

def check_mount():
    if not os.path.ismount(MOUNT): raise StorageUnavailable(f'{MOUNT} is not mounted')
    rows = [l.split() for l in Path('/proc/mounts').read_text().splitlines()]
    src = SHARE.replace(' ', '\\040')
    if not any(r[0] in (SHARE, src) and r[1] == str(MOUNT) and r[2] == 'cifs' for r in rows):
        raise RuntimeError('archive mount is not the authorized share')
    if not ROOT.is_dir(): raise StorageUnavailable(f'{ROOT} not visible')

def files_for(jid):
    d = BASE / 'jobs' / jid
    keep = lambda p: p.is_file() and (p.name.startswith('extend.') or p.name in ('production.tpr', 'production.cpt', 'tpr_diff.txt', 'mdrun.stdout'))
    return sorted([p for p in d.iterdir() if keep(p) and not p.name.endswith('.tmp')])

def manifest_for(jid):
    progress(state='hashing_server_files', job=jid)
    entries = [{'relative': p.name, 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in files_for(jid)]
    m = {'job': jid, 'created': now(), 'server_dir': str(BASE / 'jobs' / jid), 'state': state(jid), 'files': entries}
    write_json(BASE / 'jobs' / jid / 'archive_manifest.json', m); return m

def copy_verified(src, dst, e, jid, i, n):
    if dst.exists():
        progress(state='verifying_existing_archive_file', job=jid, file=e['relative'], file_index=i, files=n, file_bytes=e['bytes'])
        if dst.stat().st_size == e['bytes'] and sha(dst) == e['sha256']: return 'existing_verified'
        raise RuntimeError(f'existing archive file differs, preserved for review: {dst}')
    part = dst.with_name(dst.name + '.partial'); h = hashlib.sha256(); done = 0; t0 = time.monotonic(); last = 0
    with open(src, 'rb') as fi, open(part, 'wb') as fo:
        for b in iter(lambda: fi.read(8 << 20), b''):
            fo.write(b); h.update(b); done += len(b); el = time.monotonic() - t0
            if el - last >= 10:
                progress(state='transferring', job=jid, file=e['relative'], file_index=i, files=n, bytes=done, file_bytes=e['bytes'], MiB_s=round(done / 1048576 / max(el, 1e-3), 1)); last = el
        fo.flush(); os.fsync(fo.fileno())
    if done != e['bytes'] or h.hexdigest() != e['sha256']: part.unlink(); raise RuntimeError(f'source changed during copy: {src}')
    progress(state='verifying', job=jid, file=e['relative'], file_index=i, files=n)
    if sha(part) != e['sha256']: part.unlink(); raise RuntimeError(f'reopened copy differs: {dst}')
    part.replace(dst); return 'copied_verified'

def archive(jid):
    check_mount()
    m = manifest_for(jid); out = DEST / jid; out.mkdir(parents=True, exist_ok=True)
    results = {}
    for i, e in enumerate(m['files'], 1):
        results[e['relative']] = copy_verified(BASE / 'jobs' / jid / e['relative'], out / e['relative'], e, jid, i, len(m['files']))
    write_json(out / 'archive_manifest.json', m)
    rec = {'job': jid, 'verified': True, 'archived': now(), 'destination': str(out), 'transport': 'server to mounted SMB share (direct)',
           'files_verified': len(m['files']), 'results': results, 'files': m['files']}
    write_json(out / 'archive_receipt.json', rec)
    if json.loads((out / 'archive_receipt.json').read_text(encoding='utf-8')) != rec: raise RuntimeError('receipt reopen differs')
    write_json(BASE / 'jobs' / jid / 'archive_receipt.json', rec)
    set_state(jid, phase='archived', archive=str(out), archive_verified=now(), archive_files=len(m['files']))

def main():
    with open(BASE / 'archive_queue.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log = open(BASE / 'archive.log', 'a', buffering=1)
        print(f'{now()} archive queue start', file=log)
        while True:
            ids = jobs(); st = {j: state(j) for j in ids}
            todo = [j for j in ids if st[j].get('phase') in ('completed', 'completed_archive_failed')
                    or (st[j].get('phase') == 'archived' and not (BASE / 'jobs' / j / 'archive_receipt.json').exists())]
            if all(st[j].get('phase') == 'archived' and (BASE / 'jobs' / j / 'archive_receipt.json').exists() for j in ids):
                progress(state='all_jobs_archived'); print(f'{now()} all jobs archived', file=log); return
            if not todo:
                progress(state='waiting_for_completed_job', archived=sum(st[j].get('phase') == 'archived' for j in ids), total=len(ids)); time.sleep(60); continue
            j = todo[0]
            try:
                archive(j); print(f'{now()} archived and verified {j}', file=log)
            except StorageUnavailable as e:
                progress(state='waiting_for_storage', error=str(e), server_files_retained=True); print(f'{now()} storage unavailable: {e}', file=log); time.sleep(60)
            except Exception as e:
                set_state(j, phase='completed_archive_failed', archive_error=str(e))
                progress(state='retry_after_error', job=j, error=str(e), server_files_retained=True)
                print(f'{now()} archive error {j}: {e}\n{traceback.format_exc()}', file=log); time.sleep(300)

if __name__ == '__main__': main()
