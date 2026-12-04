"""Watch one authorized BUAA allocation and deploy one finite experiment queue.

Windows controller: Python + asyncssh, isolated Edge CDP, DPAPI credentials.
No hosted Codex automation is needed. Keep Windows and EasyConnect running.
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def decrypt_credentials(path):
    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]
    encrypted = path.read_bytes()
    buffer = (ctypes.c_ubyte * len(encrypted)).from_buffer_copy(encrypted)
    source = Blob(len(encrypted), buffer)
    target = Blob()
    unprotect = ctypes.windll.crypt32.CryptUnprotectData
    unprotect.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    unprotect.restype = wintypes.BOOL
    if not unprotect(ctypes.byref(source), None, None, None, None, 0, ctypes.byref(target)):
        raise ctypes.WinError()
    try:
        return json.loads(ctypes.string_at(target.data, target.size).decode('utf-8'))
    finally:
        ctypes.memset(target.data, 0, target.size)
        ctypes.windll.kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        ctypes.windll.kernel32.LocalFree(target.data)


def validate_endpoint(host, port, user, expected_user):
    if not ipaddress.ip_address(host).is_private:
        raise ValueError('SSH address is outside the private campus network.')
    if user != expected_user or not 1 <= int(port) <= 65535:
        raise ValueError('Unexpected SSH username or port.')
    return dict(host=host, port=int(port), user=user)


def extract_endpoint(page, expected_user):
    for endpoint in page.get('endpoints', []):
        return validate_endpoint(endpoint['host'], endpoint.get('port') or 22,
                                 endpoint['user'], expected_user)
    for command in page.get('commands', []):
        tokens = shlex.split(command)
        if not tokens or tokens[0] != 'ssh':
            continue
        port = 22
        for index, token in enumerate(tokens):
            if token == '-p' and index + 1 < len(tokens):
                port = int(tokens[index + 1])
            elif re.fullmatch(r'-p\d+', token):
                port = int(token[2:])
        destination = next((t for t in tokens[1:] if re.fullmatch(r'[\w.-]+@[\d.]+', t)), None)
        if destination:
            user, host = destination.split('@', 1)
            return validate_endpoint(host, port, user, expected_user)
    return None


def portal(config):
    command = [config['pwsh'], '-NoProfile', '-File', config['portal_script'],
               '-Profile', config['profile'], '-Job', config['job'],
               '-CredentialFile', config['credential_file'], '-Username', config['user'],
               '-Action', 'Refresh']
    result = subprocess.run(command, capture_output=True, timeout=75, encoding='utf-8', errors='replace',
                            creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        # CDP/PowerShell diagnostics can contain page expressions. Do not log them.
        raise RuntimeError('Scoped portal check failed; browser/VPN/login may be unavailable.')
    return json.loads(result.stdout.lstrip('\ufeff'))


def ensure_browser(config):
    profile = Path(config['profile'])
    active = profile / 'DevToolsActivePort'
    if active.exists():
        try:
            import socket
            with socket.create_connection(('127.0.0.1', int(active.read_text().splitlines()[0])), timeout=2):
                return
        except (OSError, ValueError, IndexError):
            pass
    profile.mkdir(parents=True, exist_ok=True)
    subprocess.Popen([config['edge'], '--headless=new', '--disable-gpu', '--no-first-run',
                      '--disable-sync', '--disable-extensions', '--no-proxy-server',
                      '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=0',
                      '--user-data-dir=' + str(profile), config['url']],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(6)


async def ssh_connect(config, endpoint, password):
    import asyncssh
    key_file = Path(config['state_dir']) / 'ssh-host-key.json'
    class PinnedHost(asyncssh.SSHClient):
        def validate_host_public_key(self, host, addr, port, key):
            candidate = dict(host=host, port=port, key=key.export_public_key().decode().strip(),
                             fingerprint=key.get_fingerprint())
            if key_file.exists():
                saved = json.loads(key_file.read_text(encoding='utf-8'))
                return all(candidate[k] == saved[k] for k in ('host', 'port', 'key'))
            # First use is limited to the endpoint from the authenticated job
            # page. Pin immediately; later key changes must fail closed.
            atomic_json(key_file, candidate)
            return True
    return await asyncssh.connect(endpoint['host'], port=endpoint['port'],
                                  username=endpoint['user'], password=password,
                                  client_keys=[], agent_path=None, known_hosts=b'',
                                  client_factory=PinnedHost, connect_timeout=20,
                                  login_timeout=30, kex_algs=['curve25519-sha256', 'ecdh-sha2-nistp256'])


async def remote_tick(config, endpoint, password):
    connection = await ssh_connect(config, endpoint, password)
    async with connection:
        hostname = (await connection.run('hostname', check=True, timeout=15)).stdout.strip()
        if not hostname.startswith(config['job'] + '-'):
            raise RuntimeError('SSH hostname does not match the requested GPU allocation.')
        async with connection.start_sftp_client() as sftp:
            home = await sftp.realpath('.')
            remote = home + '/.cache/recursivemas-watch/' + config['job']
            run_id = config.get('run_id', '')
            if run_id:
                if not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
                    raise ValueError('Invalid continuation run identifier.')
                remote += '/' + run_id
            await sftp.makedirs(remote, exist_ok=True)
            state_file = remote + '/state.json'
            if await sftp.exists(state_file):
                async with sftp.open(state_file, 'r') as stream:
                    state = json.loads(await stream.read())
                if state.get('status') not in {'complete', 'failed'} and state.get('pid'):
                    pid = int(state['pid'])
                    alive = await connection.run('kill -0 ' + str(pid), timeout=10)
                    if alive.exit_status != 0:
                        state.update(status='failed', error='Remote queue stopped unexpectedly; inspect its logs.')
                # Keep a local copy without depending on SSH for result review.
                destination = Path(config['state_dir']) / 'remote-state.json'
                atomic_json(destination, state)
                if await sftp.exists(remote + '/bootstrap.log'):
                    tail = await connection.run('tail -c 12000 ' + shlex.quote(remote + '/bootstrap.log'), timeout=10)
                    (Path(config['state_dir']) / 'remote-bootstrap.log').write_text(tail.stdout, encoding='utf-8')
                return state
            launch_file = remote + '/launch.json'
            if await sftp.exists(launch_file):
                async with sftp.open(launch_file, 'r') as stream:
                    launch = json.loads(await stream.read())
                if time.time() - launch.get('epoch', 0) < 180:
                    return dict(status='starting', remote=remote)
                tail = await connection.run('tail -c 12000 ' + shlex.quote(remote + '/bootstrap.log'), timeout=10)
                (Path(config['state_dir']) / 'remote-bootstrap.log').write_text(tail.stdout, encoding='utf-8')
                return dict(status='failed', error='Bootstrap did not produce queue state; inspect remote-bootstrap.log.', remote=remote)
            await sftp.put(config['snapshot'], remote + '/source.tar')
            await connection.run('mkdir -p ' + shlex.quote(remote + '/source') + ' && tar -xf ' +
                                 shlex.quote(remote + '/source.tar') + ' -C ' + shlex.quote(remote + '/source'),
                                 check=True, timeout=60)
            # Find the existing project rather than altering its checkout. Run a
            # pinned source snapshot with that project's assets and result path.
            bootstrap = r'''#!/usr/bin/env zsh
set -e
source "$HOME/.zshrc"
conda activate recursivemas
project=''
for candidate in "$HOME/RecursiveMAS" "$HOME/recursiveMAS" "$HOME/workspace/RecursiveMAS" "$HOME/projects/RecursiveMAS" /workspace/RecursiveMAS /data/RecursiveMAS /root/RecursiveMAS; do
  if [[ -f "$candidate/inference/run.py" ]]; then project="$candidate"; break; fi
done
if [[ -z "$project" ]]; then
  for base in "$HOME" /workspace /workspaces /data /mnt /public/home/pengxy26; do
    [[ -d "$base" ]] || continue
    found=$(timeout 25 find "$base" -maxdepth 5 -type d -name RecursiveMAS -print -quit 2>/dev/null) || true
    if [[ -n "$found" && -f "$found/inference/run.py" ]]; then project="$found"; break; fi
  done
fi
if [[ -z "$project" ]]; then echo 'RecursiveMAS project not found'; exit 71; fi
cd "$project"
exec python __WORKER__ --job __JOB__ --repo __SOURCE__ --project "$project" --state-dir __REMOTE__ __PLAN_ARGS__
'''
            for key, value in [('__WORKER__', remote + '/source/experiments/cost/remote_buaa_queue.py'),
                               ('__JOB__', config['job']), ('__SOURCE__', remote + '/source'), ('__REMOTE__', remote)]:
                bootstrap = bootstrap.replace(key, shlex.quote(value))
            plan = config.get('plan', 'pilot')
            if plan not in {'pilot', 'validation'}:
                raise ValueError('Unknown experiment queue plan.')
            plan_args = ['--plan', plan] + (['--run-id', run_id] if run_id else [])
            bootstrap = bootstrap.replace('__PLAN_ARGS__', shlex.join(plan_args))
            async with sftp.open(remote + '/bootstrap.zsh', 'w') as stream:
                await stream.write(bootstrap)
            # Persist launch intent first. A lost SSH reply must not launch twice.
            async with sftp.open(launch_file, 'w') as stream:
                await stream.write(json.dumps(dict(epoch=time.time(), created=timestamp(), revision=config['revision'])))
            command = 'nohup zsh ' + shlex.quote(remote + '/bootstrap.zsh') + ' >' + shlex.quote(remote + '/bootstrap.log') + ' 2>&1 </dev/null &'
            await connection.run(command, check=True, timeout=20)
            await asyncio.sleep(8)
            if await sftp.exists(state_file):
                async with sftp.open(state_file, 'r') as stream:
                    return json.loads(await stream.read())
            return dict(status='starting', remote=remote)


def main():
    import msvcrt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--ssh-probe', action='store_true', help='Read-only connection test against the config probe endpoint.')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    sys.path.insert(0, config['python_packages'])
    state_dir = Path(config['state_dir'])
    state_dir.mkdir(parents=True, exist_ok=True)
    if args.ssh_probe:
        async def probe():
            credentials = decrypt_credentials(Path(config['credential_file']))
            connection = await ssh_connect(config, config['probe_endpoint'], credentials['server'])
            async with connection:
                result = await connection.run('hostname', check=True, timeout=15)
                print(json.dumps(dict(ssh_ok=True, hostname=result.stdout.strip())))
        asyncio.run(probe())
        return
    lock = (state_dir / 'watch.lock').open('a+b')
    lock.seek(0)
    if lock.read(1) == b'':
        lock.write(b'0'); lock.flush()
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print('This job watcher is already running.')
        return
    # Prevent sleep while this finite task is active; display may turn off.
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    state = dict(job=config['job'], pid=os.getpid(), started=timestamp(), interval_seconds=config['interval_seconds'])
    try:
        while True:
            delay = config['interval_seconds']
            try:
                ensure_browser(config)
                page = portal(config)
                state.update(portal_status=page['status'], checked=timestamp())
                endpoint = extract_endpoint(page, config['user'])
                if endpoint:
                    state['endpoint'] = endpoint
                    credentials = decrypt_credentials(Path(config['credential_file']))
                    remote = asyncio.run(remote_tick(config, endpoint, credentials['server']))
                    credentials = None
                    state.update(status=remote['status'], remote=remote)
                    if remote['status'] == 'starting':
                        delay = 60
                    if remote['status'] in {'complete', 'failed'}:
                        state['finished'] = timestamp()
                        state['next_check'] = None
                        atomic_json(state_dir / 'watch-state.json', state)
                        print(json.dumps(state, ensure_ascii=False), flush=True)
                        return
                else:
                    state['status'] = 'waiting_allocation'
                    if re.search('已完成|已取消|已失败|失败|已结束|Completed|Cancelled|Failed|Succeeded', page['status'], re.I):
                        state.update(status='job_ended', finished=timestamp(), next_check=None)
                        atomic_json(state_dir / 'watch-state.json', state)
                        return
                state.pop('error', None)
            except Exception as exc:
                state.update(status='retrying', checked=timestamp(), error=f'{type(exc).__name__}: {exc}')
                delay = min(300, config['interval_seconds'])
            state['next_check'] = (datetime.now(timezone.utc) + timedelta(seconds=delay)).isoformat()
            atomic_json(state_dir / 'watch-state.json', state)
            print(json.dumps(state, ensure_ascii=False), flush=True)
            if args.once:
                return
            time.sleep(delay)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
