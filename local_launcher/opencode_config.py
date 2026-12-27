"""Apply local OpenCode settings with byte-for-byte backups and scoped keys."""

import argparse
import base64
import copy
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import quote, urlencode, urlsplit

from core import DataLock, Manager, Store


def read_jsonc(raw):
    text = raw.decode('utf-8-sig')
    tokens = re.compile(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*[\s\S]*?\*/|,\s*(?=[}\]])')
    text = tokens.sub(lambda match: match[0] if match[0].startswith('"') else ' ' if match[0].startswith('/') else '', text)
    # A trailing comma can precede a comment that was removed in the first pass.
    text = re.sub(r'"(?:\\.|[^"\\])*"|,\s*(?=[}\]])', lambda match: match[0] if match[0].startswith('"') else '', text)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('OpenCode configuration must be a JSON object')
    return value


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def merged(base, updates):
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merged(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


class OpenCodeClient:
    def __init__(self, service_path):
        service = json.loads(Path(service_path).read_bytes())
        self.url = urlsplit(service['url'])
        if self.url.scheme != 'http' or self.url.hostname not in ('127.0.0.1', 'localhost', '::1') or self.url.username or self.url.password:
            raise ValueError('OpenCode service must use a local HTTP address')
        self.authorization = 'Basic ' + base64.b64encode(('opencode:' + service['password']).encode()).decode()
        self.identity = (service.get('id'), service['url'], service.get('pid'))

    def request(self, path, payload=None, timeout=5):
        conn = http.client.HTTPConnection(self.url.hostname, self.url.port or 80, timeout=timeout)
        try:
            conn.request('GET' if payload is None else 'POST', path, body=encoded(payload) if payload is not None else None,
                         headers={'Authorization': self.authorization, 'Content-Type': 'application/json'})
            response = conn.getresponse()
            raw = response.read()
            if response.status >= 300:
                raise ValueError('OpenCode API returned HTTP ' + str(response.status))
            return json.loads(raw) if raw else None
        finally:
            conn.close()

    def sessions(self):
        query = dict(parentID='null', archived='false', limit='100')
        seen = set()
        while True:
            page = self.request('/api/session?' + urlencode(query))
            yield from page['data']
            cursor = page.get('cursor', {}).get('next')
            if not cursor:
                return
            if cursor in seen:
                raise ValueError('OpenCode returned a repeated session cursor')
            seen.add(cursor)
            query['cursor'] = cursor


class OpenCodeSettings:
    def __init__(self, store, directory=None, service_path=None):
        self.store = store
        self.directory = Path(directory) if directory else Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'opencode'
        self.directory = self.directory.resolve()
        self.state_dir = self.directory / '.llama-desk'
        self.manifest = self.state_dir / 'active.json'
        self.owner = str(store.directory.resolve())
        self.lock = threading.RLock()
        self.follow_lock = threading.Lock()
        default_directory = (Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'opencode').resolve()
        default_service = Path(os.environ.get('XDG_STATE_HOME') or Path.home() / '.local/state') / 'opencode/service.json'
        self.service_path = Path(service_path) if service_path else default_service if self.directory == default_directory else self.state_dir / 'service.json'
        self.follow_status = dict(state='waiting', updated=0)

    def state(self):
        return json.loads(self.manifest.read_text(encoding='utf-8')) if self.manifest.exists() else None

    def target(self):
        jsonc = self.directory / 'opencode.jsonc'
        return jsonc if jsonc.exists() else self.directory / 'opencode.json'

    def status(self):
        state = self.state()
        active = bool(state and state.get('active'))
        target = self.directory / state['target'] if active else self.target()
        return dict(applied=active, owned=not active or state['owner'] == self.owner, config_path=str(target), backup_path=str(self.state_dir / state['backup']) if active and state['existed'] else None, can_restore=active and state['owner'] == self.owner, follow=self.follow_status if active and state['owner'] == self.owner else dict(state='disabled', updated=0))

    def sync_saved(self, export):
        with self.lock:
            state = self.state()
            if not state or not state.get('active') or state['owner'] != self.owner:
                return None
            exported = export()
            if state.get('export_sha256') != hashlib.sha256(encoded(exported)).hexdigest():
                return self.apply(exported)
            return self.status()

    def follow_sessions(self, ready=None, stop=None):
        if not self.follow_lock.acquire(blocking=False):
            return self.follow_status
        changed = self.follow_status.get('updated', 0)
        result = dict(state='disabled', updated=changed)
        try:
            with self.lock:
                state = self.state()
                if not state or not state.get('active') or state['owner'] != self.owner:
                    return result
                target = self.directory / state['target']
                raw = target.read_bytes()
                config = read_jsonc(raw)
                name = config.get('model', '')
                provider, separator, model = name.partition('/') if isinstance(name, str) else ('', '', '')
                if provider != 'llamadesk' or not separator or not model:
                    return result
                result.update(state='waiting', model=name)
                if ready and not ready(model):
                    result['reason'] = 'model-not-ready'
                    return result
                client = OpenCodeClient(self.service_path)
                signature = dict(service=list(client.identity), sha256=hashlib.sha256(raw).hexdigest())
                if state.get('loaded_config') != signature:
                    self.follow_status = {**result, 'state': 'reloading'}
                    client.request('/api/location/reload', {}, timeout=30)
                    file_lock = DataLock(self.state_dir)
                    try:
                        current = self.state()
                        if not current or not current.get('active') or current['owner'] != self.owner:
                            return result
                        current['loaded_config'] = signature
                        atomic_write(self.manifest, encoded(current))
                    finally:
                        file_lock.close()
                errors = []
                for listed in client.sessions():
                    if stop and stop.is_set():
                        return result
                    if target.read_bytes() != raw:
                        result['reason'] = 'config-changed'
                        return result
                    if not self.follows_main(listed, config, model):
                        continue
                    path = '/api/session/' + quote(listed['id'], safe='')
                    try:
                        session = client.request(path)['data']
                        if not self.follows_main(session, config, model):
                            continue
                        client.request(path + '/model', {'model': {'providerID': provider, 'id': model}})
                    except (OSError, ValueError, http.client.HTTPException) as exc:
                        errors.append(listed['id'] + ': ' + str(exc))
                        continue
                    changed += 1
                    result['updated'] = changed
                result.update(state='error' if errors else 'synced', checked_at=time.time())
                if errors:
                    result['error'] = '; '.join(errors[:3])
                return result
        except FileNotFoundError:
            result.update(state='waiting', reason='service-not-running')
            return result
        except Exception as exc:
            result.update(state='error', error=str(exc))
            return result
        finally:
            self.follow_status = result
            self.follow_lock.release()

    @staticmethod
    def follows_main(session, config, model):
        current = session.get('model') or {}
        agent = config.get('agent', {}).get(session.get('agent'), {})
        return not session.get('parentID') and not session.get('time', {}).get('archived') and agent.get('mode') != 'subagent' and not agent.get('disable') and current.get('providerID') == 'llamadesk' and current.get('id') != model

    def check_owner(self, state):
        if state and state.get('active') and state['owner'] != self.owner:
            raise ValueError('Another launcher data directory owns these OpenCode settings. Restore them from that launcher first.')

    def apply(self, exported):
        with self.lock:
            file_lock = DataLock(self.state_dir)
            issued, paths = [], []
            committed = False
            try:
                previous = self.state()
                self.check_owner(previous)
                active = bool(previous and previous.get('active'))
                target = self.directory / previous['target'] if active else self.target()
                raw = target.read_bytes() if target.exists() else None
                base = read_jsonc(raw) if raw is not None else {}
                state = copy.deepcopy(previous) if active else dict(active=True, owner=self.owner, target=target.name, existed=raw is not None, backup='backups/' + time.strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(4) + '.original', keys={})
                if not active and raw is not None:
                    atomic_write(self.state_dir / state['backup'], raw)
                updated = copy.deepcopy(exported)
                for name in ('build', 'plan'):
                    existing = base.get('agent', {}).get(name, {}).get('prompt')
                    guidance = updated['agent'][name]['prompt']
                    if isinstance(existing, str) and existing:
                        updated['agent'][name]['prompt'] = existing if guidance in existing else existing + '\n\n' + guidance
                for purpose, control in (('inference', False), ('workers', True)):
                    entry = state['keys'].get(purpose)
                    path = self.state_dir / entry['file'] if entry else None
                    token = path.read_text(encoding='utf-8').strip() if path and path.exists() else ''
                    authenticated = self.store.authenticate(token) if token else None
                    if not authenticated or authenticated['id'] != entry['id'] or bool(authenticated['manage_workers']) != control:
                        if entry:
                            state.setdefault('retired_keys', []).append(entry)
                        key = self.store.create_key('OpenCode ' + purpose, manage_workers=control)
                        issued.append(key['id'])
                        relative = 'credentials/' + secrets.token_hex(12) + '.key'
                        path = self.state_dir / relative
                        paths.append(path)
                        atomic_write(path, key['token'].encode('utf-8'))
                        state['keys'][purpose] = dict(id=key['id'], file=relative)
                    reference = '{file:./.llama-desk/' + state['keys'][purpose]['file'] + '}'
                    if control:
                        updated['mcp']['llamadesk']['environment']['LLAMA_DESK_WORKER_KEY'] = reference
                    else:
                        updated['provider']['llamadesk']['options']['apiKey'] = reference
                result = merged(base, updated)
                if isinstance(result.get('disabled_providers'), list):
                    result['disabled_providers'] = [name for name in result['disabled_providers'] if name != 'llamadesk']
                if isinstance(result.get('enabled_providers'), list) and 'llamadesk' not in result['enabled_providers']:
                    result['enabled_providers'].append('llamadesk')
                output = encoded(result)
                state['applied_sha256'] = hashlib.sha256(output).hexdigest()
                state['export_sha256'] = hashlib.sha256(encoded(exported)).hexdigest()
                state['applied_at'] = time.time()
                atomic_write(target, output)
                try:
                    atomic_write(self.manifest, encoded(state))
                except Exception:
                    if raw is None:
                        target.unlink(missing_ok=True)
                    else:
                        atomic_write(target, raw)
                    raise
                committed = True
                for entry in state.get('retired_keys', []):
                    self.store.revoke(entry['id'])
                    (self.state_dir / entry['file']).unlink(missing_ok=True)
                return self.status()
            except Exception:
                if not committed:
                    for key_id in issued:
                        self.store.revoke(key_id)
                    for path in paths:
                        path.unlink(missing_ok=True)
                raise
            finally:
                file_lock.close()

    def restore(self):
        with self.lock:
            file_lock = DataLock(self.state_dir)
            try:
                state = self.state()
                self.check_owner(state)
                if not state or not state.get('active'):
                    return self.status()
                target = self.directory / state['target']
                original = (self.state_dir / state['backup']).read_bytes() if state['existed'] else None
                current = target.read_bytes() if target.exists() else None
                latest_backup = self.state_dir / ('backups/' + time.strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(4) + '.before-restore')
                if current is not None:
                    atomic_write(latest_backup, current)
                if original is None:
                    target.unlink(missing_ok=True)
                else:
                    atomic_write(target, original)
                for entry in [*state['keys'].values(), *state.get('retired_keys', [])]:
                    self.store.revoke(entry['id'])
                    (self.state_dir / entry['file']).unlink(missing_ok=True)
                state['active'] = False
                state['restored_at'] = time.time()
                atomic_write(self.manifest, encoded(state))
                return {**self.status(), 'restored': True, 'current_backup_path': str(latest_backup) if current is not None else None}
            finally:
                file_lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('apply', 'restore', 'status'))
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--admin-url', default='http://127.0.0.1:8787')
    parser.add_argument('--api-url', default='http://127.0.0.1:8788/v1')
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        html = opener.open(args.admin_url, timeout=3).read().decode()
    except urllib.error.URLError:
        html = None
    if html is not None:
        token = re.search(r'name="launcher-token" content="([^"]+)"', html)
        if not token:
            raise ValueError('The address does not serve Llama Desk')
        headers = {'X-Launcher-Token': token[1], 'Content-Type': 'application/json'}
        config = json.load(opener.open(urllib.request.Request(args.admin_url + '/admin/config', headers=headers)))
        if Path(config['data_dir']).resolve() != args.data_dir.resolve():
            raise ValueError('The running launcher uses another data directory')
        path = '/admin/opencode/status' if args.action == 'status' else '/admin/opencode/' + args.action
        result = json.load(opener.open(urllib.request.Request(args.admin_url + path, headers=headers, data=None if args.action == 'status' else b'{}')))
    else:
        if not (args.data_dir / 'launcher.sqlite3').is_file():
            raise ValueError('Initialize the example before configuring OpenCode')
        lock = DataLock(args.data_dir)
        manager = None
        try:
            store = Store(args.data_dir)
            manager = Manager(store)
            settings = OpenCodeSettings(store)
            result = settings.apply(manager.opencode(args.api_url)) if args.action == 'apply' else getattr(settings, args.action)()
            if args.action == 'apply':
                settings.follow_sessions()
                result = settings.status()
        finally:
            if manager:
                manager.close()
            lock.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.action == 'apply':
        print('Local main sessions follow the global default while the launcher is running.')
    elif args.action == 'restore':
        print('Reload or restart OpenCode to use the changed settings in existing sessions.')


if __name__ == '__main__':
    main()
