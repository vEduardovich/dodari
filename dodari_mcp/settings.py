"""Dodari MCP settings — every value that can change lives here and only here."""

import os
from datetime import timedelta, timezone

# ── Server ──
SERVER_NAME = 'dodari'
SERVER_TITLE = 'Dodari'
VERSION = '1.0.0'
HOST = os.environ.get('DODARI_MCP_HOST', '0.0.0.0')
# The marketplace does not allow a variable named PORT, so this one has its own name
SERVER_PORT = int(os.environ.get('DODARI_MCP_PORT', '8000'))
MCP_PATH = '/mcp'
HEALTH_PATH = '/health'
MAX_REQUEST_BYTES = 1024 * 1024
LOG_TIMEZONE = timezone(timedelta(hours=9))

# ── Sizes ──
# The marketplace limit of 24,000 characters minus a margin. Applied to every tool response
RESPONSE_MAX_CHARS = 23500
# Some agents read only about the first 5,000 characters of a response, so the guide and the numbers-to-fix report fit in this
GUIDE_MAX_CHARS = 4500
REPORT_MAX_CHARS = 4500
# Source characters taken at once. The finished response holds the source once and the translation twice,
# and Korean, Japanese and Chinese grow two to four times in characters when translated into English, so they have their own values
TEXT_MAX_CHARS = {'ko': 3600, 'ja': 3600, 'zh': 2600}
TEXT_MAX_CHARS_DEFAULT = 7000
# For text longer than this, the places to cut are not listed one by one; it points to translate_whole_book
PORTION_PLAN_MAX_CHARS = 60000
# Number of source characters quoted from the start or end in messages
EXCERPT_CHARS = 80
CUE_CHARS = 30

# ── Dodari address ──
REPO_URL = 'https://github.com/vEduardovich/dodari'

# ── Name appended to the end of a translation (wording set by the project owner) ──
CREDIT_LINE = 'Dodari Translator'
