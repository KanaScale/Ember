"""LOAD the completed DP4 archive after keeping launcher threads alive."""
from pathlib import Path

import runtime_native_dp_startup as experiment

original_command = experiment.command
archive = Path('/home/kanascale/Ember/experiments/runs/runtime-native-dp4-gpu0-20261210/dp4_archive')
experiment.OUT = Path('/home/kanascale/Ember/experiments/runs/runtime-native-dp4-gpu0-20261210-final')


def command(mode):
    argv = original_command(mode)
    argv[argv.index('--archive') + 1] = str(archive)
    return argv


experiment.command = command

if __name__ == '__main__':
    experiment.main()
