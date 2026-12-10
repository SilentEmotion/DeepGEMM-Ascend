#!/usr/bin/env python3
# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""从 PC 经 SSH 在指定容器运行 TileXR worker；配置来自命令行，记录逐轮最慢 rank。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import uuid


# 只终止本次创建的 worker 进程组；不检查或清理其他任务的进程。
WORKER = r'''
import json, os, pathlib, signal, subprocess
cfg = CONFIG
output = pathlib.Path(cfg['output'])
output.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env.update(cfg['env'])
env['PYTHONPATH'] = cfg['repo'] + os.pathsep + env.get('PYTHONPATH', '')
log = output / 'worker.log'
timed_out = False
with log.open('w') as stream:
    process = subprocess.Popen(cfg['command'], cwd=cfg['repo'], env=env,
                               stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        code = process.wait(timeout=cfg['timeout'])
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            code = process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        # launcher 先退出不能证明 spawn 子进程均已退出。
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        code = process.wait(timeout=10)
records = []
for path in sorted(output.glob('rank*_tilexr_dispatch.json')):
    records.extend(json.loads(path.read_text()))
errors = [line[:600] for line in log.read_text(errors='replace').splitlines()
          if any(word in line for word in ('Error:', 'AssertionError', 'failed:', 'Exception:'))][:6]
print(json.dumps(dict(exit_code=code, timed_out=timed_out, records=records,
                     errors=errors, log=str(log))))
'''

PROBE = r'''
import concurrent.futures as cf, json, re, subprocess
devices = DEVICES
def probe(device):
    try:
        p = subprocess.run(['npu-smi', 'info', '-t', 'proc-mem', '-i', str(device)],
                           capture_output=True, text=True, timeout=10)
        state = 'indeterminate'
        if p.returncode == 0:
            if re.search(r'Process id\s*:', p.stdout):
                state = 'busy'
            elif re.search(r'NPU ID\s*:\s*' + str(device) + r'(?:\s|$)', p.stdout):
                state = 'idle'
        return dict(device=device, state=state)
    except (OSError, subprocess.TimeoutExpired):
        return dict(device=device, state='indeterminate')
with cf.ThreadPoolExecutor(max_workers=len(devices)) as pool:
    print(json.dumps(list(pool.map(probe, devices))))
'''


def ssh_json(args, host, program, timeout):
    command = [args.ssh, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6',
               '-o', 'StrictHostKeyChecking=accept-new', '-p', str(args.ssh_port),
               f'{args.user}@{host}', 'python3 -']
    result = subprocess.run(command, input=program, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'{host}: SSH exit {result.returncode}; {result.stderr[-500:]}')
    return json.loads(result.stdout)


def worker_config(args, node, run_id):
    output = f'{args.remote_run_dir}/{run_id}/node{node:02d}'
    command = [args.python, '-u', f'{args.repo}/tests/test_mega_moe.py',
               '--comm-backend', 'tilexr', '--num-processes', str(args.local_ranks),
               '--hidden', str(args.hidden), '--intermediate-hidden', str(args.intermediate_hidden),
               '--num-experts', str(args.num_experts), '--num-topk', str(args.topk),
               '--num-shared-experts', str(args.shared_experts), '--activation-clamp', str(args.clamp),
               '--num-tokens', str(args.bs), '--routing', args.routing,
               '--low-latency', str(args.low_latency), '--combine-policy', args.combine_policy,
               '--tilexr-source', args.tilexr_source, '--tilexr-install', args.tilexr_install,
               '--tilexr-domain', str(args.domain), '--tilexr-rounds', str(args.correctness_rounds),
               '--op-mode', args.op_mode, '--clock-align', '0', '--skip-prof',
               '--samples-dir', output, '--measure-timer',
               '--measurement-warmups', str(args.warmups),
               '--measurement-iterations', str(args.iterations)]
    if args.dispatch_urma:
        command.append('--dispatch-urma-write')
    return dict(repo=args.repo, output=output, command=command, timeout=args.timeout,
                env={'WORLD_SIZE': str(len(args.hosts)), 'RANK': str(node),
                     'MASTER_ADDR': args.hosts[0], 'MASTER_PORT': str(args.port),
                     'HCCL_SOCKET_IFNAME': args.interface, 'GLOO_SOCKET_IFNAME': args.interface})


def summarize(args, nodes):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
    from megamoe_tilexr_measure import summarize_rank_samples
    records = [record for node in nodes for record in node['records']]
    world = len(args.hosts) * args.local_ranks
    assert sorted(record['rank'] for record in records) == list(range(world)), 'rank 记录缺失或重复'
    expected_combine = 'tilexr-urma-v0' if args.combine_policy == 'urma-v0' else 'mte'
    for record in records:
        assert record['world_size'] == world and record['tokens_per_rank'] == args.bs
        assert record['op_mode'] == args.op_mode and record['cleanup_completed']
        assert record['combine'] == expected_combine
        assert record['dispatch'] == ('tilexr-udma-write' if args.dispatch_urma else 'tilexr-mte')
        assert record['validation_control'] == 'tilexr-bootstrap'
        assert record['torch_process_group_initialized'] is False
        if args.op_mode == 'full':
            assert all(record[key] == 'PASS' for key in ('finite_output', 'repeated_output', 'expert_counts'))
            if args.combine_policy == 'urma-v0':
                assert record['mte_combine_reference'] == 'PASS'
        else:
            assert record['correctness'] == 'PASS'
    measurements = {record['rank']: record['measurement'] for record in records}
    assert all(not value['timer'] and not value['clock_align'] for value in measurements.values())
    paired = summarize_rank_samples(measurements, world, warmups=args.warmups, iterations=args.iterations)
    maxima = [row['max_us'] for row in paired['iterations']]
    slowest = max(paired['iterations'], key=lambda row: row['max_us'])
    rank = slowest['slowest_rank']
    return dict(mean_of_round_max_us=statistics.mean(maxima), median_of_round_max_us=statistics.median(maxima),
                slowest_card_us=max(maxima), slowest_rank=rank,
                slowest_host=args.hosts[rank // args.local_ranks], slowest_device=rank % args.local_ranks,
                slowest_iteration=slowest['iteration'], round_max_us=maxima, distributions=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hosts', nargs='+', required=True)
    parser.add_argument('--repo', required=True, help='所有容器中同路径的已部署 DeepGEMM 快照')
    parser.add_argument('--tilexr-source', required=True)
    parser.add_argument('--tilexr-install', required=True)
    parser.add_argument('--container', required=True)
    parser.add_argument('--python', default='python3')
    parser.add_argument('--cann-env', default='/usr/local/Ascend/cann/set_env.sh')
    parser.add_argument('--user', default='root')
    parser.add_argument('--ssh-port', type=int, default=22)
    system_ssh = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'System32/OpenSSH/ssh.exe'
    parser.add_argument('--ssh', default=str(system_ssh) if system_ssh.is_file() else shutil.which('ssh'))
    parser.add_argument('--local-ranks', type=int, default=8)
    parser.add_argument('--bs', type=int, required=True)
    parser.add_argument('--num-experts', type=int, required=True)
    parser.add_argument('--hidden', type=int, default=5120)
    parser.add_argument('--intermediate-hidden', type=int, default=2304)
    parser.add_argument('--topk', type=int, default=6)
    parser.add_argument('--shared-experts', type=int, default=1)
    parser.add_argument('--clamp', type=float, default=10)
    parser.add_argument('--routing', choices=('balanced', 'uniform', 'skew'), default='balanced')
    parser.add_argument('--low-latency', type=int, choices=(1,), default=1)
    parser.add_argument('--dispatch-urma', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--combine-policy', choices=('mte', 'urma-v0'), default='urma-v0')
    parser.add_argument('--op-mode', choices=('full', 'dispatch', 'combine', 'no-dispatch', 'no-combine',
                                            'dispatch-combine', 'no-dispatch-combine'), default='full')
    parser.add_argument('--domain', type=int, default=60)
    parser.add_argument('--port', type=int, default=32561)
    parser.add_argument('--interface', default='enp35s0f2')
    parser.add_argument('--correctness-rounds', type=int, default=3)
    parser.add_argument('--warmups', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=30)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--wait-timeout', type=int, default=120)
    parser.add_argument('--interval', type=float, default=5)
    parser.add_argument('--remote-run-dir', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
    from megamoe_tilexr import validate_topology
    validate_topology(len(args.hosts) * args.local_ranks, args.local_ranks, args.dispatch_urma)
    if (len(set(args.hosts)) != len(args.hosts) or args.num_experts <= 0 or
            args.num_experts % (len(args.hosts) * args.local_ranks) or args.bs < 1 or
            args.warmups < 0 or args.iterations < 1 or args.correctness_rounds < 3 or
            args.timeout < 1 or args.wait_timeout < 0 or args.interval <= 0 or
            not 1 <= args.domain <= 65535 or not 1 <= args.port < 65536 - args.domain):
        parser.error('主机必须唯一，专家数须整除卡数；BS/轮数/超时/端口须合法')
    if not args.dispatch_urma and args.combine_policy != 'mte':
        parser.error('PR #5 的 TileXR URMA Combine 需要启用 URMA Dispatch')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:8]
    configs = [worker_config(args, node, run_id) for node in range(len(args.hosts))]
    if args.dry_run:
        print(json.dumps(configs, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'parameters.json').write_text(json.dumps(vars(args), default=str, indent=2))
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(args.hosts)) as pool:
        while True:
            def probe(host):
                return ssh_json(args, host, PROBE.replace('DEVICES', repr(list(range(args.local_ranks)))), 25)
            occupancy = list(pool.map(probe, args.hosts))
            (args.output / 'occupancy.json').write_text(json.dumps(dict(zip(args.hosts, occupancy)), indent=2))
            if all(device['state'] == 'idle' for devices in occupancy for device in devices):
                break
            if time.monotonic() - started >= args.wait_timeout:
                raise RuntimeError('等待空闲超时；未启动 worker')
            time.sleep(min(args.interval, max(0, args.wait_timeout - (time.monotonic() - started))))

        def run(item):
            host, cfg = item
            inside = WORKER.replace('CONFIG', repr(cfg), 1)
            bootstrap = f'. {shlex.quote(args.cann_env)} >/dev/null 2>&1 && exec {shlex.quote(args.python)} -'
            remote = ('import subprocess,sys\n'
                      f'p=subprocess.run({["docker", "exec", "-i", args.container, "bash", "-c", bootstrap]!r},'
                      f'input={inside!r},text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout={args.timeout + 45})\n'
                      'sys.stdout.write(p.stdout)\nsys.stderr.write(p.stderr)\nsys.exit(p.returncode)\n')
            result = ssh_json(args, host, remote, args.timeout + 60)
            result['host'] = host
            (args.output / f'node{args.hosts.index(host):02d}.json').write_text(json.dumps(result, indent=2))
            return result
        nodes = list(pool.map(run, zip(args.hosts, configs)))
    assert all(node['exit_code'] == 0 and not node['timed_out'] for node in nodes), 'worker 失败；见节点 JSON 与日志'
    summary = dict(metrics=summarize(args, nodes), hosts=args.hosts,
                   world=len(args.hosts) * args.local_ranks, bs=args.bs, num_experts=args.num_experts)
    summary['pass'] = True
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
