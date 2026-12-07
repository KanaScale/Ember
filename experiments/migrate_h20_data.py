"""Move the authorized h20 data trees after a checksummed rsync copy."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import time

HOME_DIR = Path('/home/kanascale')
DEST = Path('/data/nvme2/kanascale')
REPORT = HOME_DIR/'storage-migration-20261207'
RELATIVE = ['models', 'Ember/experiments/runs', 'Ember/experiments/results', '.cache']


def write(name, data):
    temporary = REPORT/(name+'.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    os.replace(temporary, REPORT/name)


def usage(path):
    s = os.statvfs(path)
    return dict(available=s.f_bavail*s.f_frsize, free=s.f_bfree*s.f_frsize)


def stage(value):
    write('progress.json', dict(stage=value, time=time.time()))
    print(value, flush=True)


def main():
    assert DEST.resolve() == DEST and DEST.is_dir() and os.access(DEST, os.W_OK)
    assert DEST.stat().st_uid == os.getuid()
    assert DEST.stat().st_dev != HOME_DIR.stat().st_dev
    assert not list(DEST.iterdir()), 'destination must initially be empty'
    assert (HOME_DIR/'data').is_symlink()
    assert os.readlink(HOME_DIR/'data') == '/data/nvme0/kanascale'
    assert not list((HOME_DIR/'data').iterdir()), 'old data directory must be empty'
    REPORT.mkdir(exist_ok=False)
    sources = [HOME_DIR/r for r in RELATIVE]
    for p in sources:
        assert p.resolve() == p and p.is_dir() and p.stat().st_uid == os.getuid(), p
        assert not p.with_name(p.name+'.migration-original-20261207').exists()
    before = dict(system=usage(HOME_DIR), data=usage(DEST))
    du = subprocess.check_output(['du','-scx','-B1',*[str(p) for p in sources]], text=True)
    required = int(du.splitlines()[-1].split()[0])
    assert before['data']['available'] > required + (20 << 30)
    write('plan.json', dict(before=before, source_du=du, sources=[str(p) for p in sources],
                           destination=str(DEST), old_data_link=os.readlink(HOME_DIR/'data')))
    paths = [str(HOME_DIR)+'/./'+r for r in RELATIVE]
    stage('copying')
    with (REPORT/'copy.log').open('w') as log:
        subprocess.run(['rsync','-aH','--relative','--info=progress2','--stats','--',
                        *paths,str(DEST)+'/'], stdout=log, stderr=subprocess.STDOUT, check=True)
    # Check every file's checksum and metadata before replacing any source path.
    for relative in RELATIVE:
        stage('verifying '+relative)
        result = subprocess.run(['rsync','-aHnc','--delete','--itemize-changes','--',
            str(HOME_DIR/relative)+'/',str(DEST/relative)+'/'], capture_output=True, text=True)
        key = relative.replace('/','_').replace('.','_')
        (REPORT/(key+'-verify.log')).write_text(result.stdout+result.stderr)
        assert result.returncode == 0 and not result.stdout and not result.stderr, relative
    # The earlier image deduplication must survive the copy.
    images = list((DEST/'Ember/experiments/results').glob('*/archive/fatbin_image_packed.img'))
    duplicates = [p for p in images if p.stat().st_size == 1591042679]
    assert len(duplicates) == 12 and len({p.stat().st_ino for p in duplicates}) == 1
    stage('switching original paths')
    backups = []
    for relative in RELATIVE:
        source, target = HOME_DIR/relative, DEST/relative
        backup = source.with_name(source.name+'.migration-original-20261207')
        temporary = source.with_name(source.name+'.migration-link-20261207')
        assert not temporary.exists() and not temporary.is_symlink()
        os.symlink(target, temporary, target_is_directory=True)
        os.rename(source, backup)
        try:
            os.replace(temporary, source)
        except BaseException:
            os.rename(backup, source)
            temporary.unlink()
            raise
        backups.append((backup, target))
        assert source.is_symlink() and source.resolve() == target
    temporary = HOME_DIR/'data.migration-link-20261207'
    assert not temporary.exists() and not temporary.is_symlink()
    os.symlink(DEST, temporary, target_is_directory=True)
    os.replace(temporary, HOME_DIR/'data')
    write('links.json', {str(HOME_DIR/r):str(DEST/r) for r in RELATIVE} |
                        {str(HOME_DIR/'data'):str(DEST)})
    stage('releasing verified original copies')
    for backup, target in backups:
        assert backup.resolve() == backup and backup.is_relative_to(HOME_DIR)
        assert backup.name.endswith('.migration-original-20261207')
        assert target.resolve().is_relative_to(DEST) and target.is_dir()
        # Detect changes since the checksum pass before removing each old tree.
        result = subprocess.run(['rsync','-aHn','--delete','--itemize-changes','--',
            str(backup)+'/',str(target)+'/'], capture_output=True, text=True)
        assert result.returncode == 0 and not result.stdout and not result.stderr, backup
        shutil.rmtree(backup)
    after = dict(system=usage(HOME_DIR), data=usage(DEST))
    write('summary.json', dict(passed=True, before=before, after=after,
        system_free_increase=after['system']['free']-before['system']['free'],
        data_used_increase=before['data']['free']-after['data']['free'],
        source_du=du, target_du=subprocess.check_output(
            ['du','-scx','-B1',*[str(DEST/r) for r in RELATIVE]],text=True),
        image_paths=12, image_unique_inodes=1, checksum_verification='all four trees passed',
        completed=time.time()))
    stage('complete')


if __name__ == '__main__':
    main()
