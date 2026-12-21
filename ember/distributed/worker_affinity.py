"""Preparation-time CPU plan: one physical core per serial worker."""
import os
from pathlib import Path
import subprocess


def startup_masks(topology, width, readers):
    """Partition a single NUMA cpuset without splitting SMT siblings."""
    cores = {}
    if len({node for _, node, _, _ in topology}) != 1:
        return ()
    for cpu, _, socket, core in sorted(topology):
        cores.setdefault((socket, core), []).append(cpu)
    if len(cores) < width * (readers + 2):
        return ()
    groups = list(cores.values())
    return tuple([cpu for core in groups[i*len(groups)//width:(i+1)*len(groups)//width]
                  for cpu in core] for i in range(width))


def select_worker_cpus(rank_nodes, topology):
    """Topology entries are (logical CPU, NUMA node, socket, physical core)."""
    cores = {}
    for cpu,node,socket,core in sorted(topology):
        cores.setdefault((socket,core),(cpu,node))
    if len(cores)<len(rank_nodes):
        return (None,)*len(rank_nodes)
    selected = [None]*len(rank_nodes)
    available = dict(cores)
    for node in sorted(set(rank_nodes)):
        ranks = [i for i,n in enumerate(rank_nodes) if n==node]
        choices = sorted((cpu,key) for key,(cpu,n) in available.items() if n==node)
        if len(choices)<len(ranks):
            choices = sorted((cpu,key) for key,(cpu,n) in available.items())
        for i,rank in enumerate(ranks):
            cpu,key = choices[i*len(choices)//len(ranks)]
            selected[rank] = cpu
            del available[key]
    return tuple(selected)


def host_topology():
    root = Path('/sys/devices/system/cpu')
    topology = []
    for cpu in sorted(os.sched_getaffinity(0)):
        directory = root/f'cpu{cpu}'
        nodes = sorted(directory.glob('node[0-9]*'))
        node = int(nodes[0].name[4:]) if nodes else -1
        topology.append((cpu,node,int((directory/'topology/physical_package_id').read_text()),
                         int((directory/'topology/core_id').read_text())))
    return topology


def gpu_node(bus):
    domain, rest = bus.split(':',1)
    pci = f'{int(domain,16):04x}:{rest.lower()}'
    return int((Path('/sys/bus/pci/devices')/pci/'numa_node').read_text())


def plan_worker_cpus(visible):
    """Respect the caller's cpuset; GPU-local cores are preferred, not reserved."""
    topology = host_topology()
    rows = subprocess.check_output(['nvidia-smi','--id='+','.join(visible),
        '--query-gpu=index,uuid,pci.bus_id','--format=csv,noheader'],text=True).splitlines()
    nodes = {}
    for row in rows:
        index,uuid,bus = (x.strip() for x in row.split(','))
        nodes[index] = nodes[uuid] = gpu_node(bus)
    return placement([nodes[g] for g in visible], topology)


def placement(rank_nodes, topology):
    cpus = select_worker_cpus(rank_nodes,topology)
    return {'version':1,'policy':'distinct-physical-core-prefer-gpu-numa',
            'rank_cpus':list(cpus),'gpu_numa_nodes':rank_nodes,
            'binding_phase':'commit-ready','lifetime':'worker-execution-thread',
            'bound':all(cpu is not None for cpu in cpus)}
