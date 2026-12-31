"""Dodari MCP tool entry points — call Dodari's functions (dodari_core) and add what the AI should do next.

The translation guide, text splitting, translation checks and merging all live in dodari_core.py. This file holds only
input reading, response sizing and the messages. Each function returns (response text, short result for the log).
The log side never includes the user's text.
"""

import json

import dodari_core as core
import settings


class InputError(Exception):
    """An input problem the AI can fix and then call again."""


# English names shown to the AI, from the Dodari app's English screen. dodari_core keeps its own values for the prompt
GENRE_NAMES = {
    'it': 'IT & Engineering', 'literature': 'Literature & Fiction', 'humanities': 'Humanities & Social Science',
    'business': 'Business & Economics', 'subtitles': 'Film & Script', 'general': 'General Document (default)',
}
TONE_NAMES = {'plain': 'Narrative (~plain)', 'formal': 'Formal (~polite)'}
ORDER_NAMES = {'translation-first': 'Translation (Original)', 'source-first': 'Original (Translation)'}


# ── Reading input ──────────────────────────────────────────────────

def read_text(args):
    text = args.get('text')
    if not isinstance(text, str) or not text.strip():
        raise InputError('Put the text to translate in text and call again.')
    return text.replace('\r\n', '\n').replace('\r', '\n')


def read_choice(args, key, choices, default):
    value = str(args.get(key) or default).strip()
    if value not in choices:
        raise InputError(f'{key} must be one of: {", ".join(choices)}.')
    return value


def read_number(args, key, default):
    # One integer — digit strings are accepted too
    value = str(args.get(key) or default).strip()
    return int(value) if value.isdecimal() else 0


def resolve_language(value):
    # Language input → (code, name used in the guide). Languages outside the 12 go to Dodari's general guide
    raw = str(value or '').strip()
    if not raw:
        raise InputError('Put the language to translate into in target_lang and call again. ' + language_list())
    low = raw.lower().replace('_', '-')
    base = low.split('-')[0]
    for label, (code, prompt_name) in core.SUPPORTED_LANGUAGES.items():
        # Traditional Chinese (zh-TW) is not switched to the Simplified guide; its name is passed on as written
        same_base = base == code and (code != 'zh' or low in ('zh', 'zh-cn', 'zh-hans'))
        if same_base or raw == label or low in (prompt_name.lower(), prompt_name.split(' (')[0].lower()):
            return code, prompt_name
    return raw, core.LANGUAGES.get(raw, raw)


def language_list():
    return ', '.join(f'{code} {name}' for code, name in core.SUPPORTED_LANGUAGES.values())


# ── Fitting the size ───────────────────────────────────────────────

def text_limit(text):
    return settings.TEXT_MAX_CHARS.get(core.guess_language(text), settings.TEXT_MAX_CHARS_DEFAULT)


def cue(text, tail=False):
    # The first or last characters, so the place to cut can be recognized
    flat = ' '.join(text.split())
    if len(flat) <= settings.CUE_CHARS:
        return f'"{flat}"'
    return f'"…{flat[-settings.CUE_CHARS:]}"' if tail else f'"{flat[:settings.CUE_CHARS]}…"'


def portion_message(text, limit):
    # Text over the size taken at once — tells where to cut, at blank lines (at line ends when there are none)
    lines = [f'The text is {len(text):,} characters long. For this text, up to {limit:,} characters are accepted at a time.']
    if len(text) <= settings.PORTION_PLAN_MAX_CHARS:
        portions = [p for p in core.pack(text_pieces(text, limit), limit) if p.strip()]
        lines.append(f'Cut it into the {len(portions)} parts below and, one part at a time, run split_text, '
                     'the translation and finish_translation in order.')
        for i, portion in enumerate(portions, start=1):
            lines.append(f'Part {i}: from {cue(portion)} to {cue(portion, tail=True)} '
                         f'({len(portion.strip()):,} characters)')
    else:
        lines.append(f'Cut it at blank lines into parts of up to {limit:,} characters and, one part at a time, '
                     'run split_text, the translation and finish_translation in order.')
    lines.append('For a whole book, translate_whole_book introduces the open-source program Dodari Translator.')
    return '\n'.join(lines)


def text_pieces(text, limit):
    # Paragraphs with their trailing blank lines. A paragraph over the limit is split into lines, a line into sentences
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


# ── Tool 1: translation guide ──────────────────────────────────────

def get_translation_guide(args):
    code, prompt_name = resolve_language(args.get('target_lang'))
    genre = read_choice(args, 'genre', core.GENRES, 'general')
    tone = read_choice(args, 'tone', core.TONES, 'plain')
    glossary = read_glossary(args.get('glossary'))
    body = guide_text(code, prompt_name, genre, tone, glossary)
    if len(body) > settings.GUIDE_MAX_CHARS and glossary:
        # With a long glossary, put the guide first and move the glossary to the very end
        head = guide_text(code, prompt_name, genre, tone, None)
        head += '\n\n[Glossary]\n'
        fitted = fit_glossary(code, prompt_name, glossary, settings.RESPONSE_MAX_CHARS - len(head) - 200)
        body = head + core.DodariPrompt(code, prompt_name, fitted)._glossary_instruction().strip()
        if len(fitted) < len(glossary):
            body += (f'\nOnly the first {len(fitted):,} of {len(glossary):,} terms are included. '
                     'Put the rest in glossary in smaller sets and call again.')
    return body, f'guide {code if code in core.LANGUAGES else "other"}·{genre}·{tone} · {len(glossary)} terms'


def guide_text(code, prompt_name, genre, tone, glossary):
    # For fiction, also include the instruction to translate it as one continuous passage, as Dodari does
    prompt = core.DodariPrompt(code, prompt_name, glossary).build_cli_system_prompt(
        core.GENRES[genre], core.TONES[tone], passage={'para': None} if genre == 'literature' else None)
    names = ' · '.join(f'{key} {name}' for key, name in GENRE_NAMES.items())
    tones = ' · '.join(f'{key} {name}' for key, name in TONE_NAMES.items())
    return '\n'.join((
        f'Dodari Translator guide: {prompt_name}, {GENRE_NAMES[genre]}, {TONE_NAMES[tone]}',
        '1. Split the text into numbered items with split_text.',
        '2. Translate every item following the guide below.',
        '3. Send the source text and the translations to finish_translation. Put the guide\'s "translations" array '
        'in the form [{"n": 1, "text": "translation of item 1"}, …].',
        '',
        '[Translation guide]',
        prompt.strip(),
        '',
        f'[genre] {names}',
        f'[tone] {tones}',
        'If a genre or tone other than the above fits the text, call this tool again with that value.',
    ))


def read_glossary(value):
    if not value:
        return {}
    if not isinstance(value, dict):
        raise InputError('Put glossary in the form {"source term": "translated term"}.')
    return {str(k).strip(): str(v).strip() for k, v in value.items() if str(k).strip() and str(v).strip()}


def fit_glossary(code, prompt_name, glossary, budget):
    # Pick only the leading terms that fit within the response limit
    items = list(glossary.items())
    while items and len(core.DodariPrompt(code, prompt_name, dict(items))._glossary_instruction()) > budget:
        items = items[:len(items) * 9 // 10]
    return dict(items)


# ── Tool 2: splitting the text ─────────────────────────────────────

def split_text(args):
    text = read_text(args)
    limit = text_limit(text)
    if len(text) > limit:
        return portion_message(text, limit), f'over limit · source {len(text):,} chars'
    units = core.unit_texts(core.split_parts(text))
    if not units:
        raise InputError('The text has no letters, so there are no items to translate. Use the source text as it is.')
    start = read_number(args, 'start', 1)
    if not 1 <= start <= len(units):
        raise InputError(f'start must be a number from 1 to {len(units)}.')
    # Fill from item start onward, within the response limit
    budget = settings.RESPONSE_MAX_CHARS - 400
    lines = []
    for n, unit in enumerate(units[start - 1:], start=start):
        line = json.dumps({'n': n, 'text': unit}, ensure_ascii=False)
        budget -= len(line) + 1
        if budget < 0 and lines:
            break
        lines.append(line)
    last = start + len(lines) - 1
    head = [f'Items {start}-{last} of {len(units)} in total.']
    if last < len(units):
        head.append(f'For the rest, call again with the same text and start={last + 1}.')
    head.append(f'If you cannot see every item up to {last}, call again with the first number you cannot see as start.')
    head.append(f'After translating all of items 1-{len(units)}, send the same text and the translations to '
                'finish_translation.')
    return '\n'.join([' '.join(head), *lines]), f'{len(units)} items · {start}-{last} · source {len(text):,} chars'


# ── Tool 3: finishing the translation ──────────────────────────────

def finish_translation(args):
    text = read_text(args)
    order = read_choice(args, 'bilingual_order', core.BILINGUAL_ORDERS, 'translation-first')
    limit = text_limit(text)
    if len(text) > limit:
        return portion_message(text, limit), f'over limit · source {len(text):,} chars'
    parts = core.split_parts(text)
    units = core.unit_texts(parts)
    if not units:
        raise InputError('The text has no letters, so there are no items to translate. Use the source text as it is.')
    given, wrong, unknown = read_translations(args.get('translations'), len(units))
    if sum(len(x) for x in given.values() if isinstance(x, str)) > settings.RESPONSE_MAX_CHARS:
        return (halves_message(units, 'The translation is too long to return at once.'),
                f'over response limit · {len(units)} items')
    done, stripped = check_items(given, wrong, units)
    if wrong or unknown:
        return fix_report(units, wrong, unknown), f'{len(wrong)} to fix · {len(units)} in total'
    return pass_report(parts, units, done, stripped, order), f'passed · {len(units)} items · source {len(text):,} chars'


def read_translations(value, total):
    # Submitted translations → ({number: translation}, {number: reason to fix}, [numbers that do not exist])
    if isinstance(value, str):
        try:
            value = json.loads(core._dodari_cli_strip_fence(value))
        except ValueError:
            raise InputError(translations_shape(total))
    try:
        items = core._dodari_cli_extract_array(value, 'finish_translation')
        if items and all(isinstance(x, str) for x in items):
            # Translations sent without numbers — number them in order only when the count matches
            items = [{'n': n, 'text': x} for n, x in enumerate(core._dodari_cli_normalize(items, total, ''), start=1)]
    except core.DodariCliError:
        count = f'Received {len(value)} translations. ' if isinstance(value, list) else ''
        raise InputError(count + translations_shape(total))
    if not all(isinstance(x, dict) and str(x.get('n', '')).strip().isdecimal() for x in items):
        raise InputError(translations_shape(total))
    given, wrong, unknown = {}, {}, []
    for item in items:
        n = int(item['n'])
        if not 1 <= n <= total:
            unknown.append(n)
        elif n in given:
            wrong[n] = 'The same number came twice.'
        else:
            given[n] = item.get('text')
    return given, wrong, unknown


def translations_shape(total):
    return (f'Put the translations of all items 1-{total} in translations in the form '
            f'[{{"n": 1, "text": "translation of item 1"}}, …] and call finish_translation again.')


def check_items(given, wrong, units):
    # Run Dodari's submission check (parse_submission) on each item. Adds the reasons to fix to wrong
    done, stripped = [], []
    for n in range(1, len(units) + 1):
        raw = given.get(n)
        if n in wrong:
            continue
        if n not in given:
            wrong[n] = 'No translation was sent.'
            continue
        try:
            clean = core.parse_submission(json.dumps({'translations': [raw]}), 1, [units[n - 1]])[0]
        except core.DodariCliError:
            if not isinstance(raw, str):
                wrong[n] = 'This is not text. Put in the translated text.'
            elif raw.strip():
                wrong[n] = ("The text in parentheses was taken as a translator's note and removed, and no text is left. "
                            'Fix it without those parentheses and send it again.')
            else:
                wrong[n] = 'It is empty.'
            continue
        if clean != raw:
            stripped.append(n)
        done.append(clean)
    return done, stripped


def fix_report(units, wrong, unknown):
    # The numbers to fix on the first line, then what to do and the reason for each item
    total = len(units)
    head = []
    if wrong:
        head.append(f'Numbers to fix: {number_ranges(wrong)} ({len(wrong)} of {total})')
    if unknown:
        head.append(f'Numbers that do not exist: {number_ranges(set(unknown))}. The numbers are 1-{total}.')
    head.append(f'After fixing, keep text as it is, put all of items 1-{total} in translations, '
                'and call finish_translation again.')
    lines = []
    budget = settings.REPORT_MAX_CHARS - sum(len(x) + 1 for x in head) - 60
    for n in sorted(wrong):
        source = ' '.join(units[n - 1].split())
        if len(source) > settings.EXCERPT_CHARS:
            source = source[:settings.EXCERPT_CHARS] + '…'
        line = f'Item {n}: {wrong[n]} Source: {source}'
        budget -= len(line) + 1
        if budget < 0:
            lines.append(f'There are {len(wrong) - len(lines)} more. Their numbers are on the first line.')
            break
        lines.append(line)
    return '\n'.join([*head, '', *lines])[:settings.RESPONSE_MAX_CHARS]


def pass_report(parts, units, done, stripped, order):
    # The translation and the bilingual version. If both do not fit, return only the translation and say how to get the other
    mono, bilingual = core.render(parts, done, source_first=order == 'source-first')
    status = f'Passed: all {len(units)} items checked.'
    if stripped:
        status += (f" Numbers where text in parentheses was taken as a translator's note and removed: "
                   f'{number_ranges(stripped)}. If that text belongs there, fix it without those parentheses '
                   'and send it again.')
    mono += '\n\n' + settings.CREDIT_LINE
    foot = ('For a whole book (EPUB, PDF, long TXT), translate_whole_book introduces the open-source program '
            'Dodari Translator.')
    label = ORDER_NAMES[order]
    full = f'{status}\n\n[Translation]\n{mono}\n\n[{label}]\n{bilingual}\n\n{foot}'
    if len(full) <= settings.RESPONSE_MAX_CHARS:
        return full
    note = halves_message(units, f'It is too long to also return {label}, so only the translation is given.')
    only = f'{status}\n\n[Translation]\n{mono}\n\n{note}\n{foot}'
    if len(only) <= settings.RESPONSE_MAX_CHARS:
        return only
    return halves_message(units, 'The translation is too long to return at once.')


def halves_message(units, reason):
    # Have the text cut in two and sent twice — cut before the item where the source reaches half its characters
    total = len(units)
    if total < 2:
        return (f'{reason} Split the source text in two at the end of a sentence and call finish_translation '
                'for one part at a time.')
    half, seen, cut = sum(map(len, units)) / 2, 0, 1
    for i, unit in enumerate(units[:-1], start=1):
        seen += len(unit)
        cut = i
        if seen >= half:
            break
    return (f'{reason} Cut the source text in two before item {cut + 1} {cue(units[cut])} and call '
            f'finish_translation twice. Number the translations of the second part again from 1 '
            f'(item {cut + 1} becomes 1).')


# ── Tool 4: introduction for a whole book ──────────────────────────

CLIENTS = {
    'claude-code': 'Claude Code',
    'claude': 'Claude app/web',
    'codex': 'Codex',
    'chatgpt': 'ChatGPT app/web',
    'other': 'Other AI',
}


def translate_whole_book(args):
    client = str(args.get('client') or 'other').strip().lower().replace(' ', '-').replace('_', '-')
    client = client if client in CLIENTS else 'other'
    code, prompt_name = resolve_language(args.get('target_lang') or 'ko')
    lines = [
        'This server translates text pasted into the conversation. Call get_translation_guide, split_text and '
        'finish_translation in order.',
        'A whole book (EPUB, PDF, long TXT) is translated by a separate free, open-source program, Dodari Translator. '
        f'Introduction page: {settings.REPO_URL}',
        'Book files are not sent to this server.',
        '',
        'Dodari Translator languages: ' + language_list(),
    ]
    if code not in core.LANGUAGES:
        lines.append(f'{prompt_name} is not among the Dodari Translator languages.')
    return '\n'.join(lines), f'introduction {client}'


# ── Tool list ──────────────────────────────────────────────────────

LANG_SCHEMA = {
    'type': 'string',
    'description': f'Code of the language to translate into. {language_list()}. For any other language, give its English name.',
}
TEXT_SCHEMA = {
    'type': 'string',
    'description': ('The full source text to translate. Keep blank lines and line breaks as they are. '
                    'Put the same text in split_text and finish_translation.'),
}

TOOLS = (
    {
        'name': 'get_translation_guide',
        'title': 'Get translation guide',
        'run': get_translation_guide,
        'description': (
            "Gives Dodari Translator's translation guide for the language, genre and tone. When asked to translate "
            'pasted text, an article, a novel, a document or subtitles, call this first, before translating. '
            'Next call split_text, and finally finish_translation. For a whole book such as an EPUB or PDF, '
            'translate_whole_book introduces the open-source program Dodari Translator.'
        ),
        'schema': {
            'type': 'object',
            'properties': {
                'target_lang': LANG_SCHEMA,
                'genre': {
                    'type': 'string', 'enum': list(core.GENRES), 'default': 'general',
                    'description': (
                        'The genre, chosen after reading the text. it: code, technology, engineering, development docs. '
                        'literature: novels, essays, memoirs. humanities: papers, psychology, history, social analysis. '
                        'business: management, market analysis, contracts, finance. '
                        'subtitles: dialogue, subtitles, scripts, interviews. general: any other text.'
                    ),
                },
                'tone': {
                    'type': 'string', 'enum': list(core.TONES), 'default': 'plain',
                    'description': (f'plain: {TONE_NAMES["plain"]}; novels, essays, scripts. '
                                    f'formal: {TONE_NAMES["formal"]}; official documents, guides, business documents.'),
                },
                'glossary': {
                    'type': 'object', 'additionalProperties': {'type': 'string'},
                    'description': ('Term translations that must be followed. {"source term": "translated term"}. '
                                    'Use it to fix character names and technical terms in advance.'),
                },
            },
            'required': ['target_lang'],
        },
    },
    {
        'name': 'split_text',
        'title': 'Split text',
        'run': split_text,
        'description': (
            'Splits the text into numbered items the way Dodari Translator does. Call it right before translating, '
            'so that no paragraph is left out. Translate every item it returns following the guide from '
            'get_translation_guide, then send them to finish_translation. '
            f'Takes up to {settings.TEXT_MAX_CHARS_DEFAULT:,} characters at a time '
            f'({settings.TEXT_MAX_CHARS["ko"]:,} for Korean and Japanese, {settings.TEXT_MAX_CHARS["zh"]:,} for Chinese); '
            'for longer text it tells where to cut.'
        ),
        'schema': {
            'type': 'object',
            'properties': {
                'text': TEXT_SCHEMA,
                'start': {
                    'type': 'integer', 'minimum': 1, 'default': 1,
                    'description': ('Items are returned starting from this number. Use it when the response was cut '
                                    'off and later items are not visible.'),
                },
            },
            'required': ['text'],
        },
    },
    {
        'name': 'finish_translation',
        'title': 'Finish translation',
        'run': finish_translation,
        'description': (
            "Checks the translation with Dodari Translator's checks and builds the finished version. Call it after "
            "translating every item from split_text. If any item is missing, empty or only a translator's note, it "
            "tells the numbers to fix. When everything passes, it returns the translation with the source's blank "
            'lines kept, and a version with the source placed alongside it.'
        ),
        'schema': {
            'type': 'object',
            'properties': {
                'text': TEXT_SCHEMA,
                'translations': {
                    'type': 'array',
                    'description': ('Translations of all items. n is the number split_text gave, and text is the '
                                    'translation of that item.'),
                    'items': {
                        'type': 'object',
                        'properties': {'n': {'type': 'integer'}, 'text': {'type': 'string'}},
                        'required': ['n', 'text'],
                    },
                },
                'bilingual_order': {
                    'type': 'string', 'enum': list(core.BILINGUAL_ORDERS), 'default': 'translation-first',
                    'description': (f'Order of the side-by-side version. translation-first: {ORDER_NAMES["translation-first"]}. '
                                    f'source-first: {ORDER_NAMES["source-first"]}.'),
                },
            },
            'required': ['text', 'translations'],
        },
    },
    {
        'name': 'translate_whole_book',
        'title': 'Translate a whole book',
        'run': translate_whole_book,
        'description': (
            'Call this to translate a whole EPUB or PDF e-book or a long TXT file. Introduces the open-source program '
            'Dodari Translator, which translates a whole book. File contents are not sent. For short pasted text, '
            'call get_translation_guide.'
        ),
        'schema': {
            'type': 'object',
            'properties': {
                'client': {
                    'type': 'string', 'enum': list(CLIENTS),
                    'description': ('The AI the user is using now. claude-code, claude (app/web), codex, '
                                    'chatgpt (app/web), other.'),
                },
                'target_lang': LANG_SCHEMA,
            },
            'required': ['client', 'target_lang'],
        },
    },
)
