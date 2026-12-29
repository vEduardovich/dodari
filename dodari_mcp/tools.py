"""도다리 MCP 도구 입구 — 도다리 기능(dodari_core)을 부르고, AI가 다음에 할 일을 붙인다.

번역 지침·글 나누기·번역 검사·합치기는 모두 dodari_core.py 에 있다. 여기에는 입력 읽기, 응답 크기 맞추기,
안내 문구만 둔다. 함수마다 (응답 글, 로그에 남길 짧은 결과)를 돌려준다. 로그 쪽에는 이용자의 글을 넣지 않는다.
"""

import json

import dodari_core as core
import settings


class InputError(Exception):
    """AI가 고쳐서 다시 부르면 되는 입력 문제."""


# ── 입력 읽기 ──────────────────────────────────────────────────────

def read_text(args):
    text = args.get('text')
    if not isinstance(text, str) or not text.strip():
        raise InputError('text에 번역할 글을 넣어 다시 부르세요.')
    return text.replace('\r\n', '\n').replace('\r', '\n')


def read_choice(args, key, choices, default):
    value = str(args.get(key) or default).strip()
    if value not in choices:
        raise InputError(f'{key}는 {", ".join(choices)} 가운데 하나입니다.')
    return value


def read_number(args, key, default):
    # 정수 하나 — 숫자 글자도 받는다
    value = str(args.get(key) or default).strip()
    return int(value) if value.isdecimal() else 0


def resolve_language(value):
    # 언어 입력 → (코드, 지침에 넣는 이름, 한국어 이름). 12개 밖의 언어는 도다리의 일반 지침으로 넘긴다
    raw = str(value or '').strip()
    if not raw:
        raise InputError('target_lang에 옮길 언어를 넣어 다시 부르세요. ' + language_list())
    low = raw.lower().replace('_', '-')
    base = low.split('-')[0]
    for label, (code, prompt_name) in core.SUPPORTED_LANGUAGES.items():
        # 중국어 번체(zh-TW)는 간체 지침으로 바꾸지 않고 적힌 이름 그대로 넘긴다
        same_base = base == code and (code != 'zh' or low in ('zh', 'zh-cn', 'zh-hans'))
        if same_base or raw == label or low in (prompt_name.lower(), prompt_name.split(' (')[0].lower()):
            return code, prompt_name, label
    return raw, core.LANGUAGES.get(raw, raw), raw


def language_list():
    return ', '.join(f'{code} {label}' for label, (code, _name) in core.SUPPORTED_LANGUAGES.items())


# ── 크기 맞추기 ─────────────────────────────────────────────────────

def text_limit(text):
    return settings.TEXT_MAX_CHARS.get(core.guess_language(text), settings.TEXT_MAX_CHARS_DEFAULT)


def cue(text, tail=False):
    # 자를 곳을 알아보게 하는 앞머리·끝머리 글자
    flat = ' '.join(text.split())
    if len(flat) <= settings.CUE_CHARS:
        return f'"{flat}"'
    return f'"…{flat[-settings.CUE_CHARS:]}"' if tail else f'"{flat[:settings.CUE_CHARS]}…"'


def portion_message(text, limit):
    # 한 번에 받는 크기를 넘는 글 — 빈 줄(없으면 줄 끝)에서 자를 곳을 알려 준다
    lines = [f'글이 {len(text):,}자입니다. 이 글은 한 번에 {limit:,}자까지 받습니다.']
    if len(text) <= settings.PORTION_PLAN_MAX_CHARS:
        portions = [p for p in core.pack(text_pieces(text, limit), limit) if p.strip()]
        lines.append(f'아래 {len(portions)}부분으로 잘라, 한 부분씩 split_text, 번역, finish_translation을 차례로 하세요.')
        for i, portion in enumerate(portions, start=1):
            lines.append(f'{i}부분: {cue(portion)} 부터 {cue(portion, tail=True)} 까지 ({len(portion.strip()):,}자)')
    else:
        lines.append(f'빈 줄에서 {limit:,}자 아래로 잘라, 한 부분씩 split_text, 번역, finish_translation을 차례로 하세요.')
    lines.append('책 한 권이나 긴 파일이면 translate_whole_book을 부르세요. 이용자 컴퓨터의 도다리가 통째로 번역합니다.')
    return '\n'.join(lines)


def text_pieces(text, limit):
    # 빈 줄까지 붙인 문단 목록. 문단 하나가 상한을 넘으면 줄로, 줄이 넘으면 문장으로 나눈다
    pieces = []
    pos = 0
    ends = [m.end() for m in core.BLANK_SEP_RE.finditer(text)] + [len(text)]
    for end in ends:
        block = text[pos:end]
        pos = end
        if len(block) <= limit:
            pieces.append(block)
            continue
        for line in block.splitlines(keepends=True):
            pieces.extend([line] if len(line) <= limit else core.sentence_pieces(line))
    return pieces


def number_ranges(numbers):
    # [1, 2, 3, 7] → '1-3, 7'
    out = []
    for n in sorted(numbers):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ', '.join(str(a) if a == b else f'{a}-{b}' for a, b in out)


# ── 도구 1: 번역 지침 ────────────────────────────────────────────────

def get_translation_guide(args):
    code, prompt_name, label = resolve_language(args.get('target_lang'))
    genre = read_choice(args, 'genre', core.GENRES, 'general')
    tone = read_choice(args, 'tone', core.TONES, 'plain')
    glossary = read_glossary(args.get('glossary'))
    body = guide_text(code, prompt_name, label, genre, tone, glossary)
    if len(body) > settings.GUIDE_MAX_CHARS and glossary:
        # 용어집이 길면 지침을 먼저 두고 용어집을 맨 뒤로 보낸다
        head = guide_text(code, prompt_name, label, genre, tone, None)
        head += '\n\n[용어집]\n'
        fitted = fit_glossary(code, prompt_name, glossary, settings.RESPONSE_MAX_CHARS - len(head) - 200)
        body = head + core.DodariPrompt(code, prompt_name, fitted)._glossary_instruction().strip()
        if len(fitted) < len(glossary):
            body += (f'\n용어 {len(glossary):,}개 가운데 앞 {len(fitted):,}개만 실었습니다. '
                     '나머지는 glossary에 나눠 넣어 다시 부르세요.')
    return body, f'지침 {code if code in core.LANGUAGES else "기타"}·{genre}·{tone} · 용어 {len(glossary)}개'


def guide_text(code, prompt_name, label, genre, tone, glossary):
    # 소설은 도다리처럼 이어진 한 대목으로 옮기라는 지침까지 싣는다
    prompt = core.DodariPrompt(code, prompt_name, glossary).build_cli_system_prompt(
        core.GENRES[genre], core.TONES[tone], passage={'para': None} if genre == 'literature' else None)
    names = ' · '.join(f'{key} {name}' for key, name in core.GENRES.items())
    tones = ' · '.join(f'{key} {name}' for key, name in core.TONES.items())
    return '\n'.join((
        f'도다리 번역 지침: {label}, {core.GENRES[genre]}, {core.TONES[tone]}',
        '1. split_text로 글을 번호 붙은 항목으로 나눕니다.',
        '2. 아래 지침대로 모든 항목을 번역합니다.',
        '3. finish_translation에 원문 text와 번역을 보냅니다. 지침의 "translations" 배열은 '
        '[{"n": 1, "text": "1번 번역"}, …] 모양으로 넣습니다.',
        '',
        '[번역 지침]',
        prompt.strip(),
        '',
        f'[장르 genre] {names}',
        f'[말투 tone] {tones}',
        '글에 맞는 장르나 말투가 위와 다르면 그 값으로 이 도구를 다시 부르세요.',
    ))


def read_glossary(value):
    if not value:
        return {}
    if not isinstance(value, dict):
        raise InputError('glossary는 {"원문 용어": "번역어"} 모양으로 넣습니다.')
    return {str(k).strip(): str(v).strip() for k, v in value.items() if str(k).strip() and str(v).strip()}


def fit_glossary(code, prompt_name, glossary, budget):
    # 응답 상한 안에 들어가는 앞쪽 용어만 고른다
    items = list(glossary.items())
    while items and len(core.DodariPrompt(code, prompt_name, dict(items))._glossary_instruction()) > budget:
        items = items[:len(items) * 9 // 10]
    return dict(items)


# ── 도구 2: 글 나누기 ────────────────────────────────────────────────

def split_text(args):
    text = read_text(args)
    limit = text_limit(text)
    if len(text) > limit:
        return portion_message(text, limit), f'상한 넘음 · 원문 {len(text):,}자'
    units = core.unit_texts(core.split_parts(text))
    if not units:
        raise InputError('글자가 없어 번역할 항목이 없습니다. 원문을 그대로 쓰면 됩니다.')
    start = read_number(args, 'start', 1)
    if not 1 <= start <= len(units):
        raise InputError(f'start는 1-{len(units)} 가운데 하나입니다.')
    # 응답 상한 안에서 start 번부터 담는다
    budget = settings.RESPONSE_MAX_CHARS - 400
    lines = []
    for n, unit in enumerate(units[start - 1:], start=start):
        line = json.dumps({'n': n, 'text': unit}, ensure_ascii=False)
        budget -= len(line) + 1
        if budget < 0 and lines:
            break
        lines.append(line)
    last = start + len(lines) - 1
    head = [f'전체 {len(units)}개 항목 가운데 {start}-{last}번입니다.']
    if last < len(units):
        head.append(f'나머지는 같은 text에 start={last + 1}을 넣어 다시 부르세요.')
    head.append(f'{last}번까지 보이지 않으면 보이지 않는 첫 번호를 start에 넣어 다시 부르세요.')
    head.append(f'1-{len(units)}번을 모두 번역한 뒤 finish_translation에 같은 text와 번역을 보내세요.')
    return '\n'.join([' '.join(head), *lines]), f'{len(units)}개 항목 · {start}-{last}번 · 원문 {len(text):,}자'


# ── 도구 3: 번역 마무리 ───────────────────────────────────────────────

def finish_translation(args):
    text = read_text(args)
    order = read_choice(args, 'bilingual_order', core.BILINGUAL_ORDERS, 'translation-first')
    limit = text_limit(text)
    if len(text) > limit:
        return portion_message(text, limit), f'상한 넘음 · 원문 {len(text):,}자'
    parts = core.split_parts(text)
    units = core.unit_texts(parts)
    if not units:
        raise InputError('글자가 없어 번역할 항목이 없습니다. 원문을 그대로 쓰면 됩니다.')
    given, wrong, unknown = read_translations(args.get('translations'), len(units))
    if sum(len(x) for x in given.values() if isinstance(x, str)) > settings.RESPONSE_MAX_CHARS:
        return halves_message(units, '번역이 길어 한 번에 돌려줄 수 없습니다.'), f'응답 상한 넘음 · {len(units)}개 항목'
    done, stripped = check_items(given, wrong, units)
    if wrong or unknown:
        return fix_report(units, wrong, unknown), f'고칠 번호 {len(wrong)}개 · 전체 {len(units)}개'
    return pass_report(parts, units, done, stripped, order), f'통과 · {len(units)}개 항목 · 원문 {len(text):,}자'


def read_translations(value, total):
    # 번역 제출 → ({번호: 번역}, {번호: 고칠 까닭}, [없는 번호])
    if isinstance(value, str):
        try:
            value = json.loads(core._dodari_cli_strip_fence(value))
        except ValueError:
            raise InputError(translations_shape(total))
    try:
        items = core._dodari_cli_extract_array(value, 'finish_translation')
        if items and all(isinstance(x, str) for x in items):
            # 번호 없이 온 번역 — 개수가 맞을 때만 차례대로 번호를 붙인다
            items = [{'n': n, 'text': x} for n, x in enumerate(core._dodari_cli_normalize(items, total, ''), start=1)]
    except core.DodariCliError:
        count = f'받은 번역은 {len(value)}개입니다. ' if isinstance(value, list) else ''
        raise InputError(count + translations_shape(total))
    if not all(isinstance(x, dict) and str(x.get('n', '')).strip().isdecimal() for x in items):
        raise InputError(translations_shape(total))
    given, wrong, unknown = {}, {}, []
    for item in items:
        n = int(item['n'])
        if not 1 <= n <= total:
            unknown.append(n)
        elif n in given:
            wrong[n] = '같은 번호가 두 번 왔습니다.'
        else:
            given[n] = item.get('text')
    return given, wrong, unknown


def translations_shape(total):
    return (f'translations에 1-{total}번 번역을 모두 [{{"n": 1, "text": "1번 번역"}}, …] 모양으로 넣어 '
            'finish_translation을 다시 부르세요.')


def check_items(given, wrong, units):
    # 도다리의 제출 검사(parse_submission)를 항목마다 돌린다. wrong 에 고칠 까닭을 더한다
    done, stripped = [], []
    for n in range(1, len(units) + 1):
        raw = given.get(n)
        if n in wrong:
            continue
        if n not in given:
            wrong[n] = '번역이 오지 않았습니다.'
            continue
        try:
            clean = core.parse_submission(json.dumps({'translations': [raw]}), 1, [units[n - 1]])[0]
        except core.DodariCliError:
            if not isinstance(raw, str):
                wrong[n] = '글자가 아닙니다. 번역한 글을 넣으세요.'
            elif raw.strip():
                wrong[n] = '괄호 안의 글을 번역자 주석으로 보고 지워 남은 글이 없습니다. 그 괄호 없이 고쳐 다시 보내세요.'
            else:
                wrong[n] = '비어 있습니다.'
            continue
        if clean != raw:
            stripped.append(n)
        done.append(clean)
    return done, stripped


def fix_report(units, wrong, unknown):
    # 고칠 번호를 첫 줄에, 그다음 할 일과 항목마다의 까닭
    total = len(units)
    head = []
    if wrong:
        head.append(f'고칠 번호: {number_ranges(wrong)} (전체 {total}개 가운데 {len(wrong)}개)')
    if unknown:
        head.append(f'없는 번호: {number_ranges(set(unknown))}. 번호는 1-{total}번입니다.')
    head.append(f'고친 뒤 text는 그대로 두고 translations에 1-{total}번을 모두 넣어 finish_translation을 다시 부르세요.')
    lines = []
    budget = settings.REPORT_MAX_CHARS - sum(len(x) + 1 for x in head) - 60
    for n in sorted(wrong):
        source = ' '.join(units[n - 1].split())
        if len(source) > settings.EXCERPT_CHARS:
            source = source[:settings.EXCERPT_CHARS] + '…'
        line = f'{n}번: {wrong[n]} 원문: {source}'
        budget -= len(line) + 1
        if budget < 0:
            lines.append(f'그 밖에 {len(wrong) - len(lines)}개가 더 있습니다. 번호는 첫 줄에 있습니다.')
            break
        lines.append(line)
    return '\n'.join([*head, '', *lines])[:settings.RESPONSE_MAX_CHARS]


def pass_report(parts, units, done, stripped, order):
    # 번역본과 병기본. 둘이 함께 들어가지 않으면 번역본만 돌려주고 병기본 받는 법을 알려 준다
    mono, bilingual = core.render(parts, done, source_first=order == 'source-first')
    status = f'통과: {len(units)}개 항목을 모두 확인했습니다.'
    if stripped:
        status += (f' 괄호 안의 글을 번역자 주석으로 보고 지운 번호: {number_ranges(stripped)}. '
                   '있어야 할 글이면 그 괄호 없이 고쳐 다시 보내세요.')
    mono += '\n\n' + settings.CREDIT_LINE
    foot = '책 한 권이나 긴 EPUB, PDF, TXT 파일은 translate_whole_book을 부르면 도다리로 번역하는 방법이 나옵니다.'
    label = core.BILINGUAL_ORDERS[order]
    full = f'{status}\n\n[번역문]\n{mono}\n\n[{label}]\n{bilingual}\n\n{foot}'
    if len(full) <= settings.RESPONSE_MAX_CHARS:
        return full
    note = halves_message(units, f'{label}까지 함께 돌려주기에는 길어 번역문만 드립니다.')
    only = f'{status}\n\n[번역문]\n{mono}\n\n{note}\n{foot}'
    if len(only) <= settings.RESPONSE_MAX_CHARS:
        return only
    return halves_message(units, '번역이 길어 한 번에 돌려줄 수 없습니다.')


def halves_message(units, reason):
    # 글을 반으로 잘라 두 번 부르게 한다 — 원문 글자 수가 반이 되는 항목 앞에서 자른다
    total = len(units)
    if total < 2:
        return f'{reason} 원문을 문장 끝에서 둘로 나눠 한 부분씩 finish_translation을 부르세요.'
    half, seen, cut = sum(map(len, units)) / 2, 0, 1
    for i, unit in enumerate(units[:-1], start=1):
        seen += len(unit)
        cut = i
        if seen >= half:
            break
    return (f'{reason} 원문을 {cut + 1}번 항목 {cue(units[cut])} 앞에서 둘로 잘라 finish_translation을 두 번 부르세요. '
            f'뒤쪽 글의 번역 번호는 1번부터 다시 매깁니다({cut + 1}번은 1번).')


# ── 도구 4: 책 한 권 번역 ──────────────────────────────────────────────

CLIENTS = {
    'claude-code': 'Claude Code',
    'claude': 'Claude 앱·웹',
    'codex': 'Codex',
    'chatgpt': 'ChatGPT 앱·웹',
    'other': '그 밖의 AI',
}


def translate_whole_book(args):
    client = str(args.get('client') or 'other').strip().lower().replace(' ', '-').replace('_', '-')
    client = client if client in CLIENTS else 'other'
    code, prompt_name, label = resolve_language(args.get('target_lang') or 'ko')
    lines = [
        '도다리2는 EPUB, PDF, TXT 문서를 장르와 문맥에 맞게 번역하는 다국어 번역기입니다.',
        f'이용자 컴퓨터에서 책 한 권을 통째로 번역하고, 번역문(원문) 파일과 번역문 파일을 만듭니다. {settings.REPO_URL}',
        '책 파일을 이 서버로 보내지 말고, 아래 방법을 이용자에게 알려 주세요.',
        '',
    ]
    if client == 'claude-code':
        lines += plugin_steps(prompt_name, label) + ['', '[PDF, 또는 화면으로 번역하고 싶을 때: 도다리 앱]'] + app_steps(client)
    else:
        lines += ['[EPUB, PDF, TXT: 도다리 앱]'] + app_steps(client)
    lines += ['', '도다리 번역 언어: ' + language_list()]
    if code not in core.LANGUAGES:
        lines.append(f'{label}은(는) 도다리 번역 언어에 없습니다.')
    return '\n'.join(lines), f'안내 {client}'


def plugin_steps(prompt_name, label):
    # 도다리 Claude 플러그인 README 의 명령
    return [
        '[EPUB, TXT: Claude Code 플러그인]',
        '1. 이용자가 Claude Code 입력창에 차례로 넣습니다.',
        '/plugin marketplace add vEduardovich/dodari',
        '/plugin install dodari@himion',
        f'2. 설치한 뒤 파일을 주고 {label}로 번역해 달라고 하거나 이렇게 부릅니다.',
        f'/dodari:translate book.epub to {prompt_name}',
        '끊긴 번역은 멈춘 곳부터 이어집니다.',
    ]


def app_steps(client):
    # 도다리 README "AI로 설치하기"와 "설치 및 실행"의 방법
    with_ai = [
        '필요 앱: Codex 또는 Claude Code. 최소 요금제: ChatGPT Plus 이상 또는 Claude Pro 이상.',
        '1. Codex나 Claude Code에 이렇게 입력합니다.' if client in ('claude', 'chatgpt', 'other') else '1. 이렇게 입력합니다.',
        f'{settings.REPO_URL} 도다리 설치해줘',
        '2. AI가 허용을 물으면 "허용", 로그인 창이 뜨면 로그인 후 "계속"을 누릅니다.',
        '3. 도다리 창이 열리면 파일을 올리고 번역 목표 언어를 고른 뒤 "번역 실행하기"를 누릅니다.',
        'PDF의 번역 결과는 EPUB으로 저장됩니다.',
    ]
    by_hand = [
        f'직접 설치: {settings.ZIP_URL} 을 받아 압축을 풀고, 윈도우는 start_windows.bat 더블 클릭, '
        '맥은 터미널에서 sh start_mac.sh, 우분투(Linux)는 sh start_ubuntu.sh 를 실행한 뒤 '
        f'{settings.APP_URL} 에 접속합니다.',
    ]
    return with_ai + by_hand


# ── 도구 목록 ──────────────────────────────────────────────────────

LANG_SCHEMA = {
    'type': 'string',
    'description': f'옮길 언어의 코드. {language_list()}. 다른 언어는 영어 이름으로 넣습니다.',
}
TEXT_SCHEMA = {
    'type': 'string',
    'description': '번역할 원문 전체. 빈 줄과 줄바꿈을 그대로 넣습니다. split_text와 finish_translation에 같은 글을 넣습니다.',
}

TOOLS = (
    {
        'name': 'get_translation_guide',
        'title': '번역 지침 받기',
        'run': get_translation_guide,
        'description': (
            '도다리 번역(Dodari)의 번역 지침을 언어, 장르, 말투에 맞춰 줍니다. 붙여 넣은 글이나 기사, 소설, 문서, 자막을 번역해 달라는 '
            '부탁을 받으면 번역하기 전에 먼저 부르세요. 다음에는 split_text, 끝으로 finish_translation을 부릅니다. '
            'EPUB, PDF 같은 책 파일은 translate_whole_book을 부르세요.'
        ),
        'schema': {
            'type': 'object',
            'properties': {
                'target_lang': LANG_SCHEMA,
                'genre': {
                    'type': 'string', 'enum': list(core.GENRES), 'default': 'general',
                    'description': (
                        '글을 읽고 고르는 장르. it: 코드, 기술, 공학, 개발 문서. literature: 소설, 에세이, 회고록. '
                        'humanities: 논문, 심리, 역사, 사회 분석. business: 경영, 시장 분석, 계약, 금융. '
                        'subtitles: 대화, 자막, 대본, 인터뷰. general: 그 밖의 글.'
                    ),
                },
                'tone': {
                    'type': 'string', 'enum': list(core.TONES), 'default': 'plain',
                    'description': 'plain: 서술체(~다), 소설, 에세이, 대본. formal: 경어체(~합니다), 공식 문서, 안내서, 업무 문서.',
                },
                'glossary': {
                    'type': 'object', 'additionalProperties': {'type': 'string'},
                    'description': '꼭 지킬 번역어. {"원문 용어": "번역어"}. 인물 이름과 전문 용어를 정해 두고 싶을 때 넣습니다.',
                },
            },
            'required': ['target_lang'],
        },
    },
    {
        'name': 'split_text',
        'title': '글 나누기',
        'run': split_text,
        'description': (
            '도다리 번역(Dodari)의 방식으로 글을 번호 붙은 항목으로 나눕니다. 빠뜨리는 문단 없이 번역하려고 번역 직전에 부릅니다. '
            '나온 항목을 get_translation_guide의 지침대로 모두 번역한 뒤 finish_translation에 보내세요. '
            f'한 번에 {settings.TEXT_MAX_CHARS_DEFAULT:,}자(한국어·일본어 {settings.TEXT_MAX_CHARS["ko"]:,}자, '
            f'중국어 {settings.TEXT_MAX_CHARS["zh"]:,}자)까지 받고, 더 길면 자를 곳을 알려 줍니다.'
        ),
        'schema': {
            'type': 'object',
            'properties': {
                'text': TEXT_SCHEMA,
                'start': {
                    'type': 'integer', 'minimum': 1, 'default': 1,
                    'description': '이 번호부터 돌려받습니다. 응답이 중간에 잘려 뒤쪽 항목이 보이지 않을 때 씁니다.',
                },
            },
            'required': ['text'],
        },
    },
    {
        'name': 'finish_translation',
        'title': '번역 마무리',
        'run': finish_translation,
        'description': (
            '번역을 도다리 번역(Dodari)의 검사로 확인하고 완성본을 만듭니다. split_text의 항목을 모두 번역한 뒤 부르세요. '
            '빠지거나 비었거나 번역자 주석만 있는 항목이 있으면 고칠 번호를 알려 줍니다. 모두 통과하면 원문의 빈 줄을 살린 '
            '번역문과, 원문을 나란히 붙인 글을 돌려줍니다.'
        ),
        'schema': {
            'type': 'object',
            'properties': {
                'text': TEXT_SCHEMA,
                'translations': {
                    'type': 'array',
                    'description': '모든 항목의 번역. n은 split_text가 준 번호, text는 그 항목의 번역입니다.',
                    'items': {
                        'type': 'object',
                        'properties': {'n': {'type': 'integer'}, 'text': {'type': 'string'}},
                        'required': ['n', 'text'],
                    },
                },
                'bilingual_order': {
                    'type': 'string', 'enum': list(core.BILINGUAL_ORDERS), 'default': 'translation-first',
                    'description': '나란히 붙인 글의 순서. translation-first: 번역문(원문). source-first: 원문(번역문).',
                },
            },
            'required': ['text', 'translations'],
        },
    },
    {
        'name': 'translate_whole_book',
        'title': '책 한 권 번역하기',
        'run': translate_whole_book,
        'description': (
            'EPUB, PDF 전자책이나 긴 TXT 파일을 통째로 번역하고 싶을 때 부릅니다. 이용자 컴퓨터에 오픈소스 번역기 도다리 번역(Dodari)을 '
            '설치해 번역하는 방법을 알려 줍니다. 파일 내용은 보내지 않습니다. 붙여 넣은 짧은 글은 get_translation_guide를 부르세요.'
        ),
        'schema': {
            'type': 'object',
            'properties': {
                'client': {
                    'type': 'string', 'enum': list(CLIENTS),
                    'description': '이용자가 지금 쓰는 AI. claude-code, claude(앱·웹), codex, chatgpt(앱·웹), other.',
                },
                'target_lang': LANG_SCHEMA,
            },
            'required': ['client', 'target_lang'],
        },
    },
)
