"""LOAD the existing native DP2 archive on the requested GPU0–1 pair."""
from pathlib import Path

import runtime_native_dp_startup as experiment

original_command = experiment.command
archive = Path('/home/kanascale/Ember/experiments/runs/runtime-native-dp-20261210/dp2_archive')
experiment.GPU_IDS = ('0', '1')
experiment.DP_SIZE = 2
experiment.LEASE = 'r_171bbbe20dc94d8ab0f453b9438592e5'
experiment.OUT = Path('/home/kanascale/Ember/experiments/runs/runtime-native-dp2-gpu0-20261210-retry2')


def command(mode):
    argv = original_command(mode)
    argv[argv.index('--archive') + 1] = str(archive)
    return argv


experiment.command = command

if __name__ == '__main__':
    experiment.main()
