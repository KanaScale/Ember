"""One scoped maintenance operation; preserve archive paths and audit removals."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import time

ROOT = Path('/home/kanascale/Ember/experiments')
REPORT = Path('/home/kanascale/storage-cleanup-20261207')
DIGEST = 'e886691e7fcdc4f52c399fb98b0ebdb4cf1d09f1d4046dbf49f676959890e920'
NAMES = [
    'h20-2026-11-27-chunk-prefill-boundary-16',
    'h20-2026-11-27-chunk-prefill-profile-long',
    'h20-2026-11-27-flashinfer',
    'h20-2026-11-27-flashinfer-boundary',
    'h20-2026-11-27-flashinfer-boundary-v2',
    'h20-2026-11-27-flashinfer-profile',
    'h20-2026-11-27-flashinfer-profile-long',
    'h20-2026-11-27-full-prefill-boundary',
    'h20-2026-11-27-full-prefill-profile-long',
    'h20-2026-11-27-graph-prefill-boundary',
    'h20-2026-11-27-graph-prefill-profile-long',
    'h20-2026-11-28-paged-prefill-suite',
]
IMAGES = [ROOT/'results'/n/'archive/fatbin_image_packed.img' for n in NAMES]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def metadata(path):
    s = path.lstat()
    return dict(path=str(path), device=s.st_dev, inode=s.st_ino, size=s.st_size,
                allocated=s.st_blocks*512, links=s.st_nlink, mtime_ns=s.st_mtime_ns,
                mode=s.st_mode, uid=s.st_uid, gid=s.st_gid)


def safe_regular(path):
    assert path.resolve() == path and path.is_relative_to(ROOT), path
    s = path.lstat()
    assert stat.S_ISREG(s.st_mode) and s.st_uid == os.getuid(), path
    return s


def inventory():
    caches = []
    protected = hashlib.sha256()
    count = 0
    for base, dirs, files in os.walk(ROOT, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            p = Path(base)/name
            if p in IMAGES:
                continue
            source = p.parent.parent/(name.split('.')[0]+'.py')
            if (p.parent.name == '__pycache__' and name.endswith('.pyc')
                    and not p.is_symlink() and source.is_file()
                    and p.resolve() == p and p.stat().st_uid == os.getuid()):
                caches.append(metadata(p))
                continue
            m = metadata(p)
            protected.update(json.dumps(m, sort_keys=True).encode())
            count += 1
    return caches, dict(files=count, metadata_sha256=protected.hexdigest())


def usage():
    s = os.statvfs(ROOT)
    return dict(experiments_allocated=int(subprocess.check_output(
        ['du', '-sx', '-B1', str(ROOT)]).split()[0]),
        filesystem_free=s.f_bfree*s.f_frsize,
        filesystem_available=s.f_bavail*s.f_frsize)


def main():
    assert ROOT.resolve() == ROOT
    REPORT.mkdir(exist_ok=False)
    before = usage()
    original = []
    for p in IMAGES:
        s = safe_regular(p)
        assert s.st_size == 1591042679 and s.st_nlink == 1, p
        assert digest(p) == DIGEST, p
        original.append(metadata(p))
        print('verified', p.parent.parent.name, flush=True)
    assert len({(m['device'], m['inode']) for m in original}) == 12
    assert len({(m['device'], m['mode'], m['uid'], m['gid']) for m in original}) == 1
    caches, protected = inventory()
    audit = dict(started=time.time(), before=before, images=original,
                 image_sha256=DIGEST, removed_caches=caches, protected_before=protected)
    with gzip.open(REPORT/'manifest.json.gz', 'wt') as f:
        json.dump(audit, f)
    # Atomic replacement leaves each historical path continuously usable.
    canonical = IMAGES[2]
    with (REPORT/'actions.jsonl').open('w', buffering=1) as log:
        for p, old in zip(IMAGES, original):
            if p == canonical:
                continue
            assert metadata(p) == old, p
            temporary = p.with_name(p.name+'.dedup-link')
            assert not temporary.exists()
            os.link(canonical, temporary)
            os.replace(temporary, p)
            log.write(json.dumps(dict(hardlinked=str(p), target=str(canonical)))+'\n')
        print('12 archive paths now share one image', flush=True)
        for old in caches:
            p = Path(old['path'])
            safe_regular(p)
            assert metadata(p) == old, p
            assert (p.parent.parent/(p.name.split('.')[0]+'.py')).is_file(), p
            p.unlink()
        log.write(json.dumps(dict(removed_cache_files=len(caches)))+'\n')
    assert digest(canonical) == DIGEST
    assert all(os.path.samefile(p, canonical) for p in IMAGES)
    assert canonical.stat().st_nlink == 12
    remaining, protected_after = inventory()
    assert not remaining and protected_after == protected
    after = usage()
    result = dict(passed=True, before=before, after=after,
        image_paths_preserved=len(IMAGES), image_sha256=DIGEST,
        image_allocated_reclaimed=sum(m['allocated'] for m in original)-canonical.stat().st_blocks*512,
        cache_files_removed=len(caches),
        cache_allocated_removed=sum(m['allocated'] for m in caches),
        experiments_allocated_reduction=before['experiments_allocated']-after['experiments_allocated'],
        filesystem_free_increase=after['filesystem_free']-before['filesystem_free'],
        protected_after=protected_after, completed=time.time())
    (REPORT/'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
