"""Server tests — start the real server and call it with the MCP SDK client. Run: python -m unittest discover tests"""

import asyncio
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

from mcp import Client

ROOT = Path(__file__).resolve().parents[1]
SECRET = 'Zebrafish swim quietly tonight.'


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.port = free_port()
        env = {**os.environ, 'DODARI_MCP_PORT': str(self.port), 'DODARI_MCP_HOST': '127.0.0.1', 'PYTHONDONTWRITEBYTECODE': '1'}
        self.proc = subprocess.Popen([sys.executable, 'server.py'], cwd=ROOT, env=env, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for _ in range(100):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=1).read()
                return
            except OSError:
                time.sleep(0.1)
        self.stop()
        raise RuntimeError('The server did not start')

    def tearDown(self):
        self.stop()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        if not self.proc.stdout.closed:
            return self.proc.communicate(timeout=10)[0]
        return ''

    def run_client(self, mode):
        async def flow():
            async with Client(f'http://127.0.0.1:{self.port}/mcp', mode=mode) as client:
                listed = (await client.list_tools()).tools
                text = f'{SECRET}\n\nThey never stop.'
                calls = (
                    ('get_translation_guide', {'target_lang': 'ko'}),
                    ('split_text', {'text': text}),
                    ('finish_translation', {'text': text, 'translations': [{'n': 1, 'text': '제브라피시가 오늘 밤 조용히 헤엄친다.'},
                                                                           {'n': 2, 'text': '결코 멈추지 않는다.'}]}),
                    ('translate_whole_book', {'client': 'codex', 'target_lang': 'ko'}),
                )
                results = [await client.call_tool(name, args) for name, args in calls]
                return client.protocol_version, client.server_capabilities, listed, results
        return asyncio.run(flow())

    def test_tools_and_quiet_logs(self):
        for mode in ('auto', 'legacy'):
            version, caps, listed, results = self.run_client(mode)
            print(f'  {mode}: MCP {version}')
            self.assertEqual([t.name for t in listed],
                             ['get_translation_guide', 'split_text', 'finish_translation', 'translate_whole_book'])
            for tool in listed:
                notes = tool.annotations
                self.assertEqual((notes.read_only_hint, notes.destructive_hint, notes.idempotent_hint, notes.open_world_hint),
                                 (True, False, True, False))
                self.assertTrue(notes.title)
            self.assertIsNone(caps.resources)
            self.assertIsNone(caps.prompts)
            self.assertFalse(any(r.is_error for r in results))
            self.assertTrue(results[2].content[0].text.startswith('Passed: all 2 items'))
        logs = self.stop()
        self.assertIn('finish_translation · passed', logs)
        self.assertIn('done · Dodari MCP', logs)
        self.assertEqual(self.proc.returncode, 0)
        for word in ('Zebrafish', '제브라피시', 'never stop'):
            self.assertNotIn(word, logs)


if __name__ == '__main__':
    unittest.main()
