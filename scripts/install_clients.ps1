#requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateNotNullOrEmpty()]
    [ValidateSet('antigravity', 'claude-code', 'codex', 'claude-desktop')]
    [string[]]$Clients = @('antigravity', 'claude-code', 'codex', 'claude-desktop'),
    [ValidateScript({ -not [string]::IsNullOrWhiteSpace($_) })]
    [string]$SandboxRoot,
    [ValidateScript({ -not [string]::IsNullOrWhiteSpace($_) })]
    [string]$MemoryRepo,
    [ValidateScript({ -not [string]::IsNullOrWhiteSpace($_) })]
    [string]$ClaudeDesktopConfig,
    [switch]$DryRun,
    [switch]$NoClipboard
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Project Python was not found: $python"
}

# 使用 UTF-8 传递参数，避免 Windows PowerShell 的原生命令参数转义差异 (PS 5.1)

$options = @{
    repo = $repoRoot
    home = $HOME
    local_app_data = $env:LOCALAPPDATA
    roaming_app_data = $env:APPDATA
    current_dir = $PWD.ProviderPath
    sandbox = $SandboxRoot
    memory_repo = $MemoryRepo
    desktop_config = $ClaudeDesktopConfig
    clients = @($Clients | ForEach-Object { $_.ToLowerInvariant() })
    dry_run = [bool]$DryRun
} | ConvertTo-Json -Compress
$utf8 = [System.Text.UTF8Encoding]::new($false)
$payload = [Convert]::ToBase64String($utf8.GetBytes($options))

$installer = @'
import base64
import copy
import datetime as dt
from decimal import Decimal
from itertools import chain
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import tomllib

SERVER = 'personal-memory'
TOML_KEY = ('mcp_servers', SERVER)
BEGIN = '<!-- BEGIN PERSONAL_MEMORY_PROTOCOL -->'
END = '<!-- END PERSONAL_MEMORY_PROTOCOL -->'
MARKERS = re.compile(r'^[ \t]*(' + BEGIN + '|' + END + r')[ \t]*$', re.M)
JSON_WS = re.compile(r'[ \t\n]*')


def read_bytes(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def lf(raw):
    return raw.decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate JSON key')
        obj[key] = value
    return obj


def invalid_json_number(_value):
    raise ValueError('invalid JSON number')


JSON = json.JSONDecoder(object_pairs_hook=unique_object, parse_float=Decimal,
                        parse_constant=invalid_json_number)


def json_member(text, opening, key):
    pos = JSON_WS.match(text, opening + 1).end()
    while text[pos] != '}':
        name, pos = JSON.raw_decode(text, pos)
        colon = JSON_WS.match(text, pos).end()
        start = JSON_WS.match(text, colon + 1).end()
        _, end = JSON.raw_decode(text, start)
        if name == key:
            return start, end
        pos = JSON_WS.match(text, end).end()
        if text[pos] == ',':
            pos = JSON_WS.match(text, pos + 1).end()
    return None


def set_json_member(text, opening, key, value, indent, nonempty):
    value_text = json.dumps(value, ensure_ascii=False, indent=2).replace('\n', '\n' + ' ' * indent)
    span = json_member(text, opening, key)
    if span:
        start, end = span
        return text[:start] + value_text + text[end:]
    insert = '\n' + ' ' * indent + json.dumps(key) + ': ' + value_text
    if nonempty:
        insert += ','
        if text[opening + 1] == '"':
            insert += '\n' + ' ' * indent
    elif text[opening + 1] == '}':
        insert += '\n' + ' ' * (indent - 2)
    return text[:opening + 1] + insert + text[opening + 1:]


def update_json(text, server):
    root = JSON.decode(text)
    if not isinstance(root, dict):
        raise ValueError('JSON root must be an object')
    opening = JSON_WS.match(text).end()
    if 'mcpServers' not in root:
        return set_json_member(text, opening, 'mcpServers', {SERVER: server}, 2, bool(root))
    servers = root['mcpServers']
    if not isinstance(servers, dict):
        raise ValueError('mcpServers must be an object')
    if servers.get(SERVER) == server:
        return text
    servers_opening, _ = json_member(text, opening, 'mcpServers')
    return set_json_member(text, servers_opening, SERVER, server, 4, bool(servers))


def toml_value(value):
    # JSON 基本字符串与数组的写法可用于此处的 TOML 值 (str/list)

    if isinstance(value, dict):
        fields = (f'{key} = {toml_value(item)}' for key, item in value.items())
        return '{ ' + ', '.join(fields) + ' }'
    return json.dumps(value, ensure_ascii=False).replace('\x7f', r'\u007f')


# 文档先经 tomllib 校验。这里只划定文本范围，跳过四种字符串及注释中的语法字符

TOML_SYNTAX = re.compile(
    r'"""(?:\\.|"(?!"")|[^"\\])*"{3,5}'
    r"|'''(?:[^']|'(?!''))*'{3,5}"
    r'|"(?:\\.|[^"\\])*"'
    r"|'[^']*'"
    r'|(?P<mark>#[^\n]*|[={},\[\]\n])',
    re.DOTALL,
)


def toml_marks(text, start, end):
    depth = 0
    for token in TOML_SYNTAX.finditer(text, start, end):
        if token.lastgroup is None:
            continue
        mark = token[0][0]
        if mark in '[{':
            depth += 1
        elif mark in ']}':
            depth -= 1
        elif depth == 0:
            yield mark, token.start()


def toml_statements(text):
    start = 0
    equals = comment = None
    for mark, pos in chain(toml_marks(text, 0, len(text)), [('\n', len(text))]):
        if mark == '#':
            comment = pos
        elif mark == '=':
            equals = pos
        elif mark == '\n':
            end = pos if comment is None else comment
            statement = text[start:end].lstrip(' \t')
            if statement:
                left = end - len(statement)
                yield left, left + len(statement.rstrip(' \t')), equals
            start = pos + 1
            equals = comment = None


def toml_key(text):
    # 用公开解析器解码带引号、转义或点号的键

    parsed = tomllib.loads(f'{text.strip()} = 0')
    parts = []
    while isinstance(parsed, dict):
        ((key, parsed),) = parsed.items()
        parts.append(key)
    return tuple(parts)


def update_inline_servers(text, start, end, server):
    kept = []
    left = start + 1
    equals = None
    for mark, pos in chain(toml_marks(text, left, end - 1), [(',', end - 1)]):
        if mark == '=':
            equals = pos
        elif mark == ',':
            if equals is not None and toml_key(text[left:equals])[0] != SERVER:
                kept.append(text[left:pos])
            left, equals = pos + 1, None
    kept.append(f' {SERVER} = {toml_value(server)} ')
    return '{' + ','.join(kept) + '}'


def read_toml(text):
    # 对比浮点值的原本写法，包含 NaN

    return tomllib.loads(text, parse_float=lambda literal: (literal,))


def update_toml(text, server):
    original = read_toml(text)
    servers = original.get('mcp_servers', {})
    if not isinstance(servers, dict):
        raise ValueError('mcp_servers must be a TOML table')
    if servers.get(SERVER) == server:
        return text

    edits = []
    header = ()
    inline = False
    for start, end, equals in toml_statements(text):
        if equals is None:
            brackets = 2 if text.startswith('[[', start) else 1
            header = toml_key(text[start + brackets:end - brackets])
            key = header
        else:
            key = header + toml_key(text[start:equals])
        if key[:2] == TOML_KEY:
            edits.append((start, end, ''))
        elif equals is not None and key == TOML_KEY[:1]:
            value = text[equals + 1:end].lstrip(' \t')
            value_start = end - len(value)
            edits.append((value_start, end, update_inline_servers(text, value_start, end, server)))
            inline = True

    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]
    if not inline:
        table = '[mcp_servers.personal-memory]\n'
        table += ''.join(f'{key} = {toml_value(value)}\n' for key, value in server.items())
        text = append_block(text, table)
    expected = copy.deepcopy(original)
    expected.setdefault('mcp_servers', {})[SERVER] = server
    if read_toml(text) != expected:
        raise ValueError('TOML update would change settings outside mcp_servers.personal-memory')
    return text


def append_block(text, block):
    if not text:
        return block
    separator = '' if text.endswith('\n\n') else '\n' if text.endswith('\n') else '\n\n'
    return text + separator + block


def update_markdown(text, protocol):
    block = f'{BEGIN}\n{protocol}\n{END}'
    marks = list(MARKERS.finditer(text))
    if not marks:
        return append_block(text, block + '\n')
    if [mark.group(1) for mark in marks] != [BEGIN, END]:
        raise ValueError('ambiguous or incomplete Personal Memory protocol markers')
    return text[:marks[0].start()] + block + text[marks[1].end():]


def save(target, original, content):
    if read_bytes(target) != original:
        raise ValueError('file changed since preview; run the installer again')
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.tmp', dir=target.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if original is None:
            # Windows 的 rename 拒绝覆盖规划后由其他进程新建的文件

            os.rename(temp, target)
            return
        stamp = dt.datetime.now()
        while True:
            backup = target.with_name(f'{target.name}.bak.{stamp:%Y%m%d-%H%M%S}')
            try:
                stream = backup.open('xb')
                break
            except FileExistsError:
                stamp += dt.timedelta(seconds=1)
        try:
            with stream:
                stream.write(original)
                stream.flush()
                os.fsync(stream.fileno())
        except OSError:
            backup.unlink(missing_ok=True)
            raise
        if read_bytes(target) != original:
            raise ValueError('file changed during backup; run the installer again')
        os.replace(temp, target)
        print(f'  Backup: {backup}')
    finally:
        Path(temp).unlink(missing_ok=True)


def main(options):
    def absolute(value):
        return (Path(options['current_dir']) / value).resolve()

    repo = Path(options['repo'])
    templates = repo / 'plugins' / 'antigravity'
    protocol = lf((templates / 'rules' / 'personal-memory.md').read_bytes()).rstrip('\n')
    manifest = lf((templates / 'plugin.json').read_bytes())
    mcp_template = lf((templates / 'mcp_config.json').read_bytes())
    command = (repo / '.venv' / 'Scripts' / 'python.exe').as_posix()
    args = ['-m', 'personal_memory.cli', *JSON.decode(mcp_template)['mcpServers'][SERVER]['args']]
    home = Path(options['home']).resolve()
    sandbox = absolute(options['sandbox']) if options['sandbox'] else None
    if sandbox == home:
        raise ValueError('SandboxRoot must be separate from the actual user profile')
    client_home = sandbox or home
    desktop_relative = Path('Claude') / 'claude_desktop_config.json'
    roaming = Path(options['roaming_app_data'] or (home / 'AppData' / 'Roaming'))
    local = Path(options['local_app_data'] or (home / 'AppData' / 'Local'))
    official_desktop_config = roaming / desktop_relative
    legacy_desktop_config = local / 'Claude-3p' / desktop_relative.name
    if options['desktop_config']:
        desktop_config = (sandbox or Path(options['current_dir'])) / options['desktop_config']
    elif sandbox:
        desktop_config = sandbox / 'AppData' / 'Roaming' / desktop_relative
    elif not official_desktop_config.is_file() and legacy_desktop_config.is_file():
        desktop_config = legacy_desktop_config
    else:
        desktop_config = official_desktop_config
    if sandbox and 'claude-desktop' in options['clients'] and desktop_config.resolve() in {
        official_desktop_config.resolve(), legacy_desktop_config.resolve(),
    }:
        raise ValueError('Sandbox target must not resolve to the actual Claude Desktop configuration')
    memory_repo = absolute(options['memory_repo']) if options['memory_repo'] else client_home / 'ai-memory'
    config = (memory_repo / 'config.toml').as_posix()
    clients = list(dict.fromkeys(options['clients']))
    planned = []

    def plan(path, description, transform, default=''):
        target = path.resolve()
        if sandbox and not target.is_relative_to(sandbox):
            raise ValueError(f'Sandbox target resolves outside SandboxRoot: {path}')
        try:
            before = read_bytes(target)
            old = lf(before) if before is not None else default
            new = transform(old)
        except (ValueError, OSError) as error:
            raise ValueError(f'{target}: {error}') from None
        # 已到目标状态的文件无需仅为改编码或换行格式而重写

        changed = before is None or new != old
        new = new if new.endswith('\n') else new + '\n'
        planned.append((target, description, before, new.encode('utf-8') if changed else None))

    for client in clients:
        server = {'command': command, 'args': args, 'env': {
            'PERSONAL_MEMORY_CONFIG': config, 'PERSONAL_MEMORY_REPO': memory_repo.as_posix(),
            'PERSONAL_MEMORY_AGENT': client,
        }}
        desc = f'mcpServers[{SERVER}] (PERSONAL_MEMORY_AGENT={client})'
        if client == 'antigravity':
            plugin = client_home / '.gemini' / 'config' / 'plugins' / SERVER
            plan(plugin / 'plugin.json', 'plugin manifest', lambda _: manifest)
            plan(plugin / 'mcp_config.json', desc, lambda old: update_json(old, server), mcp_template)
            plan(plugin / 'rules' / 'personal-memory.md', 'protocol rule', lambda _: protocol + '\n')
        elif client == 'claude-code':
            plan(client_home / '.claude.json', desc, lambda old: update_json(old, server), '{}\n')
            plan(client_home / '.claude' / 'CLAUDE.md', 'marked protocol block',
                 lambda old: update_markdown(old, protocol))
        elif client == 'codex':
            plan(client_home / '.codex' / 'config.toml', '[mcp_servers.personal-memory] (PERSONAL_MEMORY_AGENT=codex)',
                 lambda old: update_toml(old, server))
            plan(client_home / '.codex' / 'AGENTS.md', 'marked protocol block',
                 lambda old: update_markdown(old, protocol))
        elif client == 'claude-desktop':
            plan(desktop_config, f'Claude Desktop; {desc}',
                 lambda old: update_json(old, server), '{}\n')

    if len({target for target, _, _, _ in planned}) != len(planned):
        raise ValueError('multiple client files resolve to the same path')
    preview = options['dry_run']
    print(f'{"Dry run" if preview else "Install"}: {", ".join(clients)}')
    print(f'  command: {command}')
    print(f'  args: {json.dumps(args)}')
    print(f'  PERSONAL_MEMORY_CONFIG: {config}')
    for target, description, before, content in planned:
        action = 'Unchanged' if content is None else 'Create' if before is None else 'Update (backup first)'
        print(f'{action}: {target} [{description}]')
    if preview:
        return
    for target, _, before, content in planned:
        if content is not None:
            try:
                save(target, before, content)
            except (ValueError, OSError) as error:
                raise ValueError(f'{target}: {error}') from None


try:
    main(json.loads(base64.b64decode(sys.argv[1])))
except (ValueError, OSError) as error:
    sys.exit(f'Install failed: {error}')
'@

$previousOutputEncoding = $OutputEncoding
$previousConsoleEncoding = [Console]::OutputEncoding
try {
    $OutputEncoding = $utf8
    [Console]::OutputEncoding = $utf8
    $installer | & $python -I -B -X utf8 - $payload
    $installExit = $LASTEXITCODE
} finally {
    $OutputEncoding = $previousOutputEncoding
    [Console]::OutputEncoding = $previousConsoleEncoding
}
if ($installExit -ne 0) {
    exit $installExit
}

if ($Clients -contains 'claude-desktop') {
    $protocolPath = Join-Path $repoRoot 'plugins/antigravity/rules/personal-memory.md'
    if ($DryRun) {
        if (-not $NoClipboard) {
            Write-Output "Would copy the Personal Memory protocol from $protocolPath to the clipboard."
        }
    } elseif (-not $NoClipboard) {
        $protocolText = [System.IO.File]::ReadAllText($protocolPath, $utf8)
        Set-Clipboard -Value $protocolText
        Write-Output 'Copied the Personal Memory protocol to the clipboard.'
    }
    Write-Output "Paste the protocol into Claude Desktop Custom Instructions if available. Source: $protocolPath"
}
