"""도다리 MCP 설정 — 바뀔 수 있는 값은 모두 여기에만 둔다."""

import os
from datetime import timedelta, timezone

# ── 서버 ──
SERVER_NAME = 'dodari'
SERVER_TITLE = '도다리 Dodari'
VERSION = '1.0.0'
HOST = os.environ.get('DODARI_MCP_HOST', '0.0.0.0')
# 장터가 PORT 라는 이름을 못 쓰게 해서 따로 이름을 둔다
SERVER_PORT = int(os.environ.get('DODARI_MCP_PORT', '8000'))
MCP_PATH = '/mcp'
HEALTH_PATH = '/health'
MAX_REQUEST_BYTES = 1024 * 1024
LOG_TIMEZONE = timezone(timedelta(hours=9))

# ── 크기 ──
# 장터 상한 24,000자에서 여유를 뺀 값. 모든 도구 응답에 건다
RESPONSE_MAX_CHARS = 23500
# 응답 앞 5,000자쯤만 읽는 에이전트가 있어 지침과 고칠 번호 안내는 이 안에 넣는다
GUIDE_MAX_CHARS = 4500
REPORT_MAX_CHARS = 4500
# 한 번에 받는 원문 글자 수. 완성 응답에 원문이 한 번, 번역이 두 번 들어가고
# 한국어·일본어·중국어는 영어로 옮기면 글자 수가 두 배에서 네 배로 늘어 따로 둔다
TEXT_MAX_CHARS = {'ko': 3600, 'ja': 3600, 'zh': 2600}
TEXT_MAX_CHARS_DEFAULT = 7000
# 이보다 긴 글은 자를 곳을 하나하나 알려 주지 않고 책 번역으로 안내한다
PORTION_PLAN_MAX_CHARS = 60000
# 안내에 싣는 원문 앞뒤 글자 수
EXCERPT_CHARS = 80
CUE_CHARS = 30

# ── 도다리 주소 ──
REPO_URL = 'https://github.com/vEduardovich/dodari'
ZIP_URL = 'https://github.com/vEduardovich/dodari/archive/refs/heads/main.zip'
APP_URL = 'http://127.0.0.1:7860'

# ── 번역문 끝에 붙이는 이름 (선장이 정한 문구) ──
CREDIT_LINE = '도다리 번역'
