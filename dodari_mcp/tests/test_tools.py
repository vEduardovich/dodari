"""Tool entry tests — called without starting the server. Run: python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dodari_core as core  # noqa: E402
import server  # noqa: E402
import settings  # noqa: E402
import tools  # noqa: E402

EN = 'Chapter 1\n\nIt was a bright cold day in April.\n\n\n"Are you there?" she said.\n\n* * *\n\nNo one answered.\n'
KO = ['1장', '4월의 맑고 쌀쌀한 날이었다.', '“거기 있어요?” 그녀가 말했다.', '아무도 대답하지 않았다.']


def numbered(texts):
    return [{'n': n, 'text': t} for n, t in enumerate(texts, start=1)]


def finish(**args):
    return tools.finish_translation({'text': EN, 'translations': numbered(KO), **args})[0]


class GuideTest(unittest.TestCase):
    def test_every_guide_fits(self):
        for lang in core.LANGUAGES:
            for genre in core.GENRES:
                for tone in core.TONES:
                    args = {'target_lang': lang, 'genre': genre, 'tone': tone}
                    text = tools.get_translation_guide(args)[0]
                    self.assertLessEqual(len(text), settings.GUIDE_MAX_CHARS, args)
                    self.assertNotIn('AGENTS.md', text)

    def test_long_glossary_goes_last(self):
        glossary = {f'Name {i}': f'이름 {i}' for i in range(5000)}
        text = tools.get_translation_guide({'target_lang': 'ko', 'genre': 'literature', 'glossary': glossary})[0]
        self.assertLessEqual(len(text), settings.RESPONSE_MAX_CHARS)
        self.assertLess(text.index('[tone]'), text.index('"Name 0"'))

    def test_other_language_passes(self):
        self.assertIn('into Spanish.', tools.get_translation_guide({'target_lang': 'Spanish'})[0])


class SplitTest(unittest.TestCase):
    def test_numbers(self):
        text = tools.split_text({'text': EN})[0]
        self.assertTrue(text.startswith('Items 1-4 of 4 in total.'))
        self.assertIn('{"n": 4, "text": "No one answered."}', text)

    def test_start(self):
        text = tools.split_text({'text': EN, 'start': 3})[0]
        self.assertTrue(text.startswith('Items 3-4 of 4 in total.'))
        self.assertNotIn('"n": 2', text)
        for bad in (5, -1, 'x'):
            with self.assertRaises(tools.InputError):
                tools.split_text({'text': EN, 'start': bad})

    def test_many_items_are_paged(self):
        text = 'a\n\n' * 2300
        first = tools.split_text({'text': text})[0]
        self.assertLessEqual(len(first), settings.RESPONSE_MAX_CHARS)
        self.assertRegex(first.splitlines()[0], r'same text and start=\d+\.')

    def test_long_text_gets_portions(self):
        text = ('한국어 문단입니다. ' * 40 + '\n\n') * 30
        reply = tools.split_text({'text': text})[0]
        self.assertIn('up to 3,600 characters are accepted at a time', reply)
        portions = core.pack(tools.text_pieces(text, 3600), 3600)
        self.assertEqual(''.join(portions), text)
        self.assertLessEqual(max(map(len, portions)), 3600)


class FinishTest(unittest.TestCase):
    def test_pass_keeps_blank_lines(self):
        text = finish()
        self.assertTrue(text.startswith('Passed: all 4 items'))
        mono = EN
        for source, target in zip(core.unit_texts(core.split_parts(EN)), KO):
            mono = mono.replace(source, target)
        self.assertIn(f'[Translation]\n{mono}\n', text)
        self.assertIn('[Translation (Original)]\n1장\nChapter 1\n', text)

    def test_source_first(self):
        self.assertIn('[Original (Translation)]\nChapter 1\n1장\n', finish(bilingual_order='source-first'))

    def test_missing_empty_duplicate_unknown(self):
        items = [{'n': 1, 'text': '1장'}, {'n': 1, 'text': '1장'}, {'n': 3, 'text': ' '}, {'n': 4, 'text': '끝'}, {'n': 9, 'text': 'x'}]
        text = finish(translations=items)
        self.assertTrue(text.startswith('Numbers to fix: 1-3 (3 of 4)'))
        self.assertIn('Item 1: The same number came twice.', text)
        self.assertIn('Item 2: No translation was sent. Source: It was a bright cold day in April.', text)
        self.assertIn('Item 3: It is empty.', text)
        self.assertIn('Numbers that do not exist: 9.', text)

    def test_note_filter_is_reported(self):
        text = finish(translations=numbered(KO[:3] + ['(위 문장과 연결됨)']))
        self.assertTrue(text.startswith('Numbers to fix: 4 '))
        self.assertIn("Item 4: The text in parentheses was taken as a translator's note and removed", text)
        text = finish(translations=numbered(KO[:3] + ['아무도 대답하지 않았다. (위 문장과 연결됨)']))
        self.assertIn("translator's note and removed: 4.", text)
        self.assertNotIn('연결됨', text)

    def test_plain_strings(self):
        self.assertTrue(finish(translations=KO).startswith('Passed'))
        with self.assertRaises(tools.InputError) as caught:
            finish(translations=KO[:3])
        self.assertIn('Received 3 translations.', str(caught.exception))

    def test_long_results_stay_under_limit(self):
        source = 'Word ' * 30 + '\n\n'
        text = source * (settings.TEXT_MAX_CHARS_DEFAULT // len(source))
        count = len(core.unit_texts(core.split_parts(text)))
        for size in (100, 250, 400, 2000):
            items = numbered(['가' * size] * count)
            reply = tools.finish_translation({'text': text, 'translations': items})[0]
            self.assertLessEqual(len(reply), settings.RESPONSE_MAX_CHARS, size)


class BookTest(unittest.TestCase):
    # Connector review rule — tool answers and descriptions carry no words that have the user install or run a program
    BANNED = ('/plugin', 'marketplace', 'install', '설치', '.zip', 'start_', '허용', '로그인', 'permission', 'login', 'log in', 'sign in', 'himion.com')

    def assert_clean(self, text):
        for word in self.BANNED:
            self.assertNotIn(word, text.lower())

    def test_every_client_gets_introduction_only(self):
        answers = {tools.translate_whole_book({'client': client, 'target_lang': 'ko'})[0] for client in [*tools.CLIENTS, '', 'x']}
        self.assertEqual(len(answers), 1)
        text = answers.pop()
        self.assert_clean(text)
        self.assertIn('https://github.com/vEduardovich/dodari', text)
        self.assertIn('Dodari Translator', text)
        self.assertIn(tools.language_list(), text)

    def test_unlisted_language_is_told(self):
        text = tools.translate_whole_book({'client': 'other', 'target_lang': 'Spanish'})[0]
        self.assert_clean(text)
        self.assertIn('Spanish is not among the Dodari Translator languages.', text)

    def test_descriptions_and_instructions(self):
        self.assert_clean(server.INSTRUCTIONS)
        for tool in tools.TOOLS:
            self.assertIn('Dodari Translator', tool['description'])
            self.assert_clean(tool['title'] + tool['description'] + str(tool['schema']))

    def test_other_tools_point_here_cleanly(self):
        for text in (finish(), tools.split_text({'text': 'Word. ' * 3000})[0]):
            self.assertIn('translate_whole_book', text)
            self.assert_clean(text)


if __name__ == '__main__':
    unittest.main()
