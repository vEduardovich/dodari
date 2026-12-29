"""도다리 번역 기능 — 자동 생성 파일. 손으로 고치지 않는다.

정본: 도다리 앱 dodari.py, 번역 플러그인 dodari_engine.py · dodari_txt.py · dodari_book.py
다시 만들기: python3 tools/mcp_port/mcp_port.py apply (Dodari2 저장소)
"""

import json
import re
import sys


class DodariCliError(Exception):
    pass


LANGUAGES = {
  'ko': 'Korean', 'en': 'English', 'ja': 'Japanese', 'zh': 'Chinese (Simplified)', 'fr': 'French',
  'it': 'Italian', 'nl': 'Dutch', 'da': 'Danish', 'sv': 'Swedish', 'no': 'Norwegian', 'ar': 'Arabic',
  'fa': 'Persian (Farsi)',
}
GENRES = {
  'it': 'IT 및 엔지니어링', 'literature': '문학 및 소설', 'humanities': '인문 및 사회과학',
  'business': '비즈니스 및 경제', 'subtitles': '영상 및 대본', 'general': '일반 문서(기본)',
}
TONES = {'plain': '서술체 (~다)', 'formal': '경어체 (~합니다)'}
BILINGUAL_ORDERS = {'translation-first': '번역문(원문)', 'source-first': '원문(번역문)'}
_DODARI_TRANSLATOR_NOTE_RE = re.compile(
    r'(?:위|앞|상기|해당|이)\s*문장'
    r'|문장[과에은의]?\s*(?:연결|연속|포함|계속|이어|통합|생략)'
    r'|\d\s*번(?:\s*문장)?[과의은에]'
    r'|번역(?:이|을|은)?\s*불가|번역함'
    r'|판독\s*불가'
    r'|문장이\s*불완전'
    r'|중복\s*내용'
    r'|원문\s*유지'
)


def _dodari_strip_translator_notes(text, source=None):
    if not text or '(' not in text:
        return text
    if source and ('(' in source or '（' in source):
        return text
    cleaned = re.sub(r'\([^()]*\)', lambda m: '' if _DODARI_TRANSLATOR_NOTE_RE.search(m.group()) else m.group(), text)
    if cleaned != text:
        cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip()
    return cleaned


def _dodari_cli_normalize(items, expected_count, source):
    if not isinstance(items, list):
        raise DodariCliError(f'{source}: "translations" is not an array')
    if len(items) != expected_count:
        raise DodariCliError(
          f'{source}: expected {expected_count} translations, got {len(items)}'
        )
    return [x if isinstance(x, str) else str(x) for x in items]


def _dodari_cli_extract_array(obj, source):
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ('translations', 'translation', 'result', 'results'):
            if isinstance(obj.get(key), list):
                return obj[key]
    raise DodariCliError(f'{source}: no "translations" array in response')


def _dodari_cli_strip_fence(text):
    s = str(text).strip()
    if s.startswith('```'):
        s = re.sub(r'^```[a-zA-Z]*\s*', '', s)
        s = re.sub(r'\s*```$', '', s)
    return s.strip()


SENT_ABBREVIATIONS = frozenset({
    'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'mt', 'vs', 'etc', 'e.g', 'i.e', 'cf', 'no', 'nos',
    'vol', 'vols', 'fig', 'figs', 'ch', 'chap', 'p', 'pp', 'ed', 'eds', 'gen', 'col', 'lt', 'sgt', 'capt',
    'cmdr', 'rev', 'hon', 'gov', 'sen', 'rep', 'inc', 'ltd', 'co', 'corp', 'dept', 'univ', 'approx', 'est',
    'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'sept', 'oct', 'nov', 'dec', 'u.s', 'u.k', 'a.m', 'p.m',
})
SENT_BREAK_RE = re.compile(r'[.!?…]+["\'”’»)\]]*(?=\s)|[。！？]+[」』”’）)\]]*')
SENT_CLOSERS = '"\'”’»)]'


def regex_sent_tokenize(text):
    sentences = []
    start = 0
    for m in SENT_BREAK_RE.finditer(text):
        end = m.end()
        if m.group().rstrip(SENT_CLOSERS) == '.':
            word = re.search(r'([A-Za-z][A-Za-z.]*)$', text[start:m.start()])
            if word and (len(word.group(1)) == 1 or word.group(1).lower().rstrip('.') in SENT_ABBREVIATIONS):
                continue
        following = re.match(r'\s*(\S)', text[end:])
        if following and following.group(1).islower():
            continue
        piece = text[start:end].strip()
        if piece:
            sentences.append(piece)
        start = end
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


sent_tokenize = regex_sent_tokenize
TXT_MAX_UNIT_CHARS = 2000
TXT_WRAPPED_LINE_MAX = 100
BLANK_SEP_RE = re.compile(r'\n[ \t　]*\n(?:[ \t　]*\n)*')


def is_translatable(text):
    return any(ch.isalpha() for ch in text)


def pack(pieces, limit):
    out = []
    current = ''
    for piece in pieces:
        if current and len(current) + len(piece) > limit:
            out.append(current)
            current = ''
        current += piece
    if current:
        out.append(current)
    return out


def sentence_pieces(text):
    pieces = []
    pos = 0
    for sentence in sent_tokenize(text):
        idx = text.find(sentence, pos)
        if idx < 0:
            continue
        end = idx + len(sentence)
        pieces.append(text[pos:end])
        pos = end
    if pos < len(text):
        if pieces:
            pieces[-1] += text[pos:]
        else:
            pieces.append(text[pos:])
    return pieces


def split_long(text):
    if len(text) <= TXT_MAX_UNIT_CHARS:
        return [text]
    lines = re.findall(r'[^\n]*\n|[^\n]+$', text)
    if len(lines) > 1:
        pieces = []
        for line in lines:
            pieces.extend(split_long(line))
    else:
        pieces = sentence_pieces(text)
    return pack(pieces, TXT_MAX_UNIT_CHARS)


def unit_parts(text, mid_line=False, cont=False):
    if not text:
        return []
    if not is_translatable(text):
        return [text]
    core = text.strip()
    lead = text[:len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    return [{'lead': lead, 'src': core, 'trail': trail, 'mid_line': mid_line, 'cont': cont}]


def block_parts(block):
    if not block:
        return []
    lines = block.split('\n')
    if len(lines) > 1 and max(len(line) for line in lines) > TXT_WRAPPED_LINE_MAX:
        texts = [line + '\n' for line in lines[:-1]] + [lines[-1]]
    else:
        texts = [block]
    parts = []
    for text in texts:
        pieces = split_long(text)
        for i, piece in enumerate(pieces):
            mid_line = not piece.endswith('\n') and i < len(pieces) - 1
            parts.extend(unit_parts(piece, mid_line, cont=i > 0))
    return parts


def split_parts(text):
    parts = []
    pos = 0
    for m in BLANK_SEP_RE.finditer(text):
        parts.extend(block_parts(text[pos:m.start()]))
        parts.append(m.group())
        pos = m.end()
    parts.extend(block_parts(text[pos:]))
    return parts


def unit_texts(parts):
    return [p['src'] for p in parts if isinstance(p, dict)]


def render(parts, translations, source_first=False):
    mono = []
    bilingual = []
    t_idx = 0
    for part in parts:
        if not isinstance(part, dict):
            mono.append(part)
            bilingual.append(part)
            continue
        src = part['src']
        trans = translations[t_idx] if t_idx < len(translations) else None
        t_idx += 1
        trans = str(trans).replace('\r\n', '\n').replace('\r', '\n').strip() if trans is not None else ''
        if not trans or trans == src.strip():
            mono.append(part['lead'] + src + part['trail'])
            bilingual.append(part['lead'] + src + part['trail'])
            continue
        indent = part['lead'].rsplit('\n', 1)[-1]
        first, second = (src, trans) if source_first else (trans, src)
        trail_bi = '\n' if part.get('mid_line') else part['trail']
        mono.append(part['lead'] + trans + part['trail'])
        bilingual.append(part['lead'] + first + '\n' + indent + second + trail_bi)
    return ''.join(mono), ''.join(bilingual)


def guess_language(text):
    sample = text[:20000]
    counts = {'hangul': 0, 'kana': 0, 'han': 0, 'arabic': 0, 'persian': 0, 'letters': 0}
    for ch in sample:
        if not ch.isalpha():
            continue
        counts['letters'] += 1
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
            counts['hangul'] += 1
        elif 0x3040 <= code <= 0x30FF:
            counts['kana'] += 1
        elif 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
            counts['han'] += 1
        elif 0x0600 <= code <= 0x06FF:
            counts['arabic'] += 1
            if ch in 'پچژگکی':
                counts['persian'] += 1
    letters = counts['letters'] or 1
    if counts['hangul'] / letters > 0.3:
        return 'ko'
    if counts['kana'] / letters > 0.1:
        return 'ja'
    if counts['han'] / letters > 0.3:
        return 'zh'
    if counts['arabic'] / letters > 0.3:
        return 'fa' if counts['persian'] / max(counts['arabic'], 1) > 0.02 else 'ar'
    return None


def parse_submission(raw, expected, sources=None):
    text = eng._dodari_cli_strip_fence(raw or '')
    if not text:
        raise eng.DodariCliError('submission is empty')
    try:
        payload = json.loads(text)
    except Exception as err:
        raise eng.DodariCliError(f'submission is not valid JSON ({err})')
    items = eng._dodari_cli_extract_array(payload, 'submission')
    eng._dodari_cli_normalize(items, expected, 'submission')
    wrong = [i + 1 for i, x in enumerate(items) if not isinstance(x, str)]
    if wrong:
        raise eng.DodariCliError(f'submission: items {wrong} are not strings — every item must be one translated string')
    cleaned = [eng._dodari_strip_translator_notes(x, sources[i] if sources else None) for i, x in enumerate(items)]
    empty = [i + 1 for i, x in enumerate(cleaned) if not x.strip()]
    if empty:
        raise eng.DodariCliError(f'submission: items {empty} are empty or only a translator note — '
                                 'put the translation in every item')
    return cleaned


SUPPORTED_LANGUAGES = {
    '한국어':     ('ko', 'Korean'),
    '영어':       ('en', 'English'),
    '일본어':     ('ja', 'Japanese'),
    '중국어':     ('zh', 'Chinese (Simplified)'),
    '프랑스어':   ('fr', 'French'),
    '이탈리아어': ('it', 'Italian'),
    '네덜란드어': ('nl', 'Dutch'),
    '덴마크어':   ('da', 'Danish'),
    '스웨덴어':   ('sv', 'Swedish'),
    '노르웨이어': ('no', 'Norwegian'),
    '아랍어':     ('ar', 'Arabic'),
    '페르시아어': ('fa', 'Persian (Farsi)'),
}
GENRE_CHOICES_KO   = ["IT 및 엔지니어링", "문학 및 소설", "인문 및 사회과학", "비즈니스 및 경제", "영상 및 대본", "일반 문서(기본)"]
KO_NOUN_PHRASE_RULE = ("단, 제목·소제목·표의 칸·그림 설명·목록 항목처럼 서술어가 없는 짧은 명사구는 문장으로 바꾸지 말고 "
                       "'~이다'·'~한다'·'~입니다'를 붙이지 않은 명사형 그대로 번역하십시오. ")
EPUB_TOKEN_RE = re.compile(r'⟦(/?)([CF])(\d+)⟧')
GLOSSARY_PROMPT_FULL_MAX = 50


def _dodari_glossary_for_texts(glossary, texts):
    joined = '\n'.join(str(t) for t in (texts or ()))
    picked = {}
    for src, tgt in dict(glossary or {}).items():
        key = str(src).strip()
        if not key or key not in joined:
            continue
        if all(ord(ch) < 0x250 for ch in key if ch.isalpha()):
            if not re.search(r'(?<!\w)' + re.escape(key) + r'(?!\w)', joined):
                continue
        picked[src] = tgt
    return picked


NOVEL_CONTEXT_SENTENCES = 5
NOVEL_QUOTE_MARKS = '“ ”, " ", ‘ ’, \' \', « »'
NOVEL_STYLE_INSTRUCTION = (
    'LITERARY FICTION — translate this as literature, not as a document. Write like a skilled literary translator '
    'writing for native {target} readers: follow natural {target} word order and rhythm, not the source syntax. '
    "Keep the author's voice, tone, imagery and metaphors; never flatten, explain or simplify figurative language. "
    'Keep questions as questions and exclamations as exclamations. Keep the narrative tense and point of view consistent. '
    'In the source, dialogue may be enclosed in any kind of quotation marks (' + NOVEL_QUOTE_MARKS + '); treat all of '
    'them as dialogue and render it as natural spoken language for each speaker, consistent within each relationship. '
    'In the translation, use the standard dialogue punctuation of {target}. The instruction below to translate '
    '"as literally as possible" applies ONLY to fragments and garbled or unreadable items; every other sentence must '
    'read as natural literary prose. '
)
NOVEL_KO_RULES = (
    "한국어 소설 번역 규칙: 그·그녀·그것·그들을 기계적으로 되풀이하지 말고, 주어가 분명하면 생략하며 필요하면 인물 이름을 쓰십시오. "
    "겹겹이 쌓인 관형절, 수동태, '~하는 것이다', '~에 의해', 불필요한 '~하고 있었다' 같은 번역투를 피하십시오. "
    "특정 상대가 아니라 사람 일반을 가리키는 영어 'you'는 생략하거나 문장을 바꿔 옮기고 '당신'·'너'로 옮기지 마십시오. "
    "대화 속에서 상대를 부르는 'you'는 두 인물의 관계에 맞게 옮기십시오. "
)
NOVEL_KO_DIALOGUE = (
    '원문 대사가 어떤 따옴표(' + NOVEL_QUOTE_MARKS + ')로 묶였든 번역문 대사는 큰따옴표(“ ”)로 묶고, 대사 안에서 다시 인용할 때만 '
    '작은따옴표(‘ ’)를 쓰십시오. 닫는 따옴표 앞에 영어식 쉼표를 찍지 마십시오(예: “지금은 힘든 때예요.” 사람들은 그렇게 말했다). '
    '대사 한 줄이 여러 번호에 걸치면 여는 따옴표는 원문이 여는 번호에, 닫는 따옴표는 원문이 닫는 번호에 두십시오. '
    '대화문은 인물 사이의 관계와 상황에 맞는 자연스러운 구어(존댓말·반말)로 옮기고, '
    '같은 두 인물 사이의 말투는 끝까지 일관되게 유지하십시오. '
)


def _dodari_novel_passage_instruction(passage, offset, count, with_context=True):
    source = passage.get('source') or []
    start = int(passage.get('start') or 0) + offset
    text = ('PASSAGE: The numbered sentences are consecutive sentences from one continuous passage of the story, '
            'in their original order. Read all of them before translating and translate them as one flowing piece of '
            'prose, but still return exactly one translation per number and do not move content from one number to '
            'another. A sentence that breaks off mid-thought continues in the next number; make them read together. ')
    para = passage.get('para')
    if para is not None:
        starts = [i + 1 for i in range(count) if start + i < len(para) and para[start + i]]
        nums = ', '.join(str(n) for n in starts)
        begins = (f'New paragraphs begin at sentences {nums}. ' if len(starts) > 1
                  else f'A new paragraph begins at sentence {nums}. ')
        if starts and starts[0] == 1:
            text += begins
        elif starts:
            text += 'Sentence 1 continues the paragraph of the preceding text. ' + begins
        else:
            text += 'All sentences continue the paragraph of the preceding text. '
    if with_context and start > 0:
        context = [EPUB_TOKEN_RE.sub('', str(s)).strip() for s in source[max(0, start - NOVEL_CONTEXT_SENTENCES):start]]
        context = [c for c in context if c]
        if context:
            text += ('\nPRECEDING CONTEXT (source text that comes right before sentence 1; it is handled elsewhere — '
                     'do not translate it and do not include it in your output; use it only for continuity):\n<<<\n'
                     + '\n'.join(context) + '\n>>>\n')
    return text


eng = sys.modules[__name__]
CLI_ISOLATION_INSTRUCTION = ''


class DodariPrompt:

    def __init__(self, target_lang, target_lang_prompt, user_glossary=None):
        self.target_lang = target_lang
        self.target_lang_prompt = target_lang_prompt
        self.user_glossary = dict(user_glossary or {})

    def _job_value(self, name):
        return getattr(self, name)

    def get_genre_prompt_extension(self, genre_val: str) -> str:
        if genre_val == GENRE_CHOICES_KO[1]:
            return "\nThe text is literary fiction (a novel or short story).\n"
        genre_map = {
            "IT 및 엔지니어링": "IT & Engineering",
            "인문 및 사회과학": "Humanities & Social Sciences",
            "비즈니스 및 경제": "Business & Economy",
            "영상 및 대본": "Subtitles & Scripts"
        }
        english_genre = genre_map.get(genre_val, "")
        if english_genre:
            return f"\nThe text is from a {english_genre}. Adapt the terminology, context, and tone appropriately.\n"
        return ""

    def get_tone_prompt_extension(self, tone_val: str, genre_val=None) -> str:
        is_formal = "경어체" in tone_val
        lang = self._job_value('target_lang')

        if lang == 'ko':
            if genre_val == GENRE_CHOICES_KO[1]:
                head = ("서술(지문)은 정중한 경어체(~합니다/~입니다)로 끝맺으십시오. " if is_formal
                        else "서술(지문)은 자연스러운 소설의 서술체(~다)로 끝맺으십시오. ")
                return head + NOVEL_KO_DIALOGUE
            if is_formal:
                return (
                    "모든 나레이션은 반드시 정중한 경어체(~합니다/~입니다)로 종결하십시오. "
                    "단, 대화문은 원문의 캐릭터 뉘앙스를 살려 자연스럽게 번역하십시오. "
                    + KO_NOUN_PHRASE_RULE
                )
            else:
                return (
                    "모든 나레이션(서술 및 묘사)은 반드시 격식 있는 서술체(~다/~라)로 종결하십시오. "
                    "단, 큰따옴표(\" \") 내의 대화문은 캐릭터 간의 관계와 상황에 맞는 자연스러운 어투(존댓말, 반말 등)를 유지하십시오. "
                    + KO_NOUN_PHRASE_RULE
                )

        elif lang == 'ja':
            if is_formal:
                return (
                    "地の文（ナレーション）はすべて丁寧語（です・ます体）で統一してください。"
                    "ただし、会話文（「」内）はキャラクターの関係性や状況に合った自然な話し方を維持してください。"
                )
            else:
                return (
                    "地の文（ナレーション）はすべて普通体（だ・である体）で統一してください。"
                    "ただし、会話文はキャラクターのニュアンスを活かした自然な表現を維持してください。"
                )

        elif lang == 'zh':
            if is_formal:
                return (
                    "所有叙述性文字（旁白、描写）请使用正式规范的书面语风格。"
                    "对话部分请根据角色关系和情境，保持自然流畅的表达。"
                )
            else:
                return (
                    "所有叙述性文字（旁白、描写）请使用简洁流畅的现代白话文风格。"
                    "对话部分请根据角色性格和情境，保持生动自然的语气。"
                )

        elif lang == 'fr':
            if is_formal:
                return (
                    "Use a formal literary register throughout the narration, with 'vous' for second-person address. "
                    "For dialogue, preserve each character's natural voice and relationship dynamics. "
                )
            else:
                return (
                    "Use a clear, natural narrative prose style with 'tu' for informal address. "
                    "For dialogue, preserve each character's authentic tone and relationships. "
                )

        elif lang == 'it':
            if is_formal:
                return (
                    "Use a formal literary register throughout the narration, with 'Lei' for second-person address. "
                    "For dialogue, preserve each character's natural voice and relationship dynamics. "
                )
            else:
                return (
                    "Use a natural, flowing narrative prose style with 'tu' for informal address. "
                    "For dialogue, preserve each character's authentic tone and relationships. "
                )

        elif lang == 'nl':
            if is_formal:
                return (
                    "Use a formal, polished written register throughout the narration, with 'u' for second-person address. "
                    "For dialogue, preserve each character's natural voice and relationship dynamics. "
                )
            else:
                return (
                    "Use a natural, clear narrative prose style with 'jij/je' for informal address. "
                    "For dialogue, preserve each character's authentic tone. "
                )

        elif lang in ('da', 'sv', 'no'):
            lang_name = {'da': 'Danish', 'sv': 'Swedish', 'no': 'Norwegian'}[lang]
            if is_formal:
                return (
                    f"Use a formal, elevated literary prose register appropriate for polished {lang_name} writing. "
                    "For dialogue, preserve each character's natural voice and social dynamics. "
                )
            else:
                return (
                    f"Use a clear, modern and natural prose style appropriate for contemporary {lang_name}. "
                    "For dialogue, preserve each character's authentic voice. "
                )

        elif lang == 'ar':
            if is_formal:
                return (
                    "استخدم أسلوب اللغة العربية الفصحى الرسمية في جميع أجزاء السرد والوصف. "
                    "أما في الحوارات، فحافظ على الأسلوب الطبيعي المناسب لشخصية كل متحدث وعلاقاته. "
                )
            else:
                return (
                    "استخدم أسلوب اللغة العربية المعاصرة الواضحة والسلسة في السرد. "
                    "أما في الحوارات، فحافظ على الأسلوب الطبيعي والحيوي لكل شخصية. "
                )

        elif lang == 'fa':
            if is_formal:
                return (
                    "در تمام بخش‌های روایی از نثر رسمی و ادبی با ضمیر محترمانه «شما» استفاده کنید. "
                    "در دیالوگ‌ها، لحن طبیعی و شخصیت هر کاراکتر را حفظ کنید. "
                )
            else:
                return (
                    "در بخش‌های روایی از نثر روان و طبیعی زبان فارسی معاصر استفاده کنید. "
                    "در دیالوگ‌ها، لحن اصیل و شخصیت هر کاراکتر را حفظ کنید. "
                )

        else:
            if is_formal:
                return (
                    "Use a formal, polished prose style throughout the narration. "
                    "For dialogue, preserve each character's natural voice and relationship dynamics. "
                )
            else:
                return (
                    "Use a clear, natural narrative prose style throughout. "
                    "For dialogue, preserve each character's authentic voice and tone. "
                )

    def _glossary_instruction(self, texts=None) -> str:
        glossary = self._job_value('user_glossary')
        if not glossary:
            return ''
        if texts is not None and len(glossary) > GLOSSARY_PROMPT_FULL_MAX:
            glossary = _dodari_glossary_for_texts(glossary, texts)
            if not glossary:
                return ''
        terms = ', '.join(f'"{src}" → "{tgt}"' for src, tgt in glossary.items())
        return f'TERMINOLOGY (Strictly enforce — no exceptions): {terms}. '

    def _literature_instruction(self, genre_val, passage=None, with_context=True, offset=0, count=None) -> str:
        if genre_val != GENRE_CHOICES_KO[1]:
            return ''
        text = NOVEL_STYLE_INSTRUCTION.format(target=self._job_value('target_lang_prompt'))
        if self._job_value('target_lang') == 'ko':
            text += NOVEL_KO_RULES
        if passage:
            text += _dodari_novel_passage_instruction(passage, offset, count or 0, with_context)
        return text

    def build_cli_system_prompt(self, genre_val: str, tone_val: str = "서술체 (~다)", texts=None, passage=None,
                                offset=0) -> str:
        genre_instruction = self.get_genre_prompt_extension(genre_val)
        tone_instruction = self.get_tone_prompt_extension(tone_val, genre_val)
        literature_instruction = self._literature_instruction(genre_val, passage, True, offset, len(texts or ()))

        glossary_instruction = self._glossary_instruction(texts)

        return (
            f"You are a professional translator. "
            f"Translate each numbered sentence given by the user into {self._job_value('target_lang_prompt')}. "
            f"{glossary_instruction}"
            f"{genre_instruction}"
            f"{tone_instruction}"
            f"{literature_instruction}"
            f'Return a JSON object with a "translations" array containing exactly one '
            f"translated string per input sentence, in the same order. "
            f"Do not merge, split, skip, or reorder sentences. "
            f"Do not add any explanation or extra text. "
            f"Every array item must contain only the translation of that sentence. "
            f"Even if a sentence is a fragment, duplicated, incomplete, or unreadable, "
            f"translate it as literally as possible. Never write remarks about a sentence, "
            f"never refer to other sentence numbers, and never add parenthetical notes of your own. "
            f"{CLI_ISOLATION_INSTRUCTION}"
        )
