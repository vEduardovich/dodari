"""도다리 MCP 서버 — Streamable HTTP(/mcp), 상태 없음.

밖으로 나가는 연결, 데이터베이스, 파일 저장이 없다. 로그에는 도구 이름·글자 수·걸린 시간만 남기고 이용자의 글은 남기지 않는다.
실행: python server.py
"""

import contextlib
import logging
import signal
import time
from datetime import datetime

import anyio
import mcp_types as types
import uvicorn
from mcp.server import Server
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse
from starlette.routing import Route

import settings
import tools

TOOLS = {tool['name']: tool for tool in tools.TOOLS}
INSTRUCTIONS = (
    '도다리(Dodari)로 글을 번역합니다. 순서: get_translation_guide로 지침을 받고, split_text로 글을 나누고, 모든 항목을 직접 번역한 뒤, '
    'finish_translation으로 확인하고 완성본을 받습니다. 책 한 권(EPUB, PDF, 긴 TXT)은 translate_whole_book이 '
    '공개 프로그램 도다리 번역(Dodari)을 소개합니다.'
)


# ── 로그 ─────────────────────────────────────────────────────────

def say(line):
    print(f'[{datetime.now(settings.LOG_TIMEZONE):%H:%M:%S}] {line}', flush=True)


def fmt_dur(sec):
    # 기간을 크기에 맞는 단위로 쓴다 (320ms · 42초 · 3분 12초 · 1일 2시간 3분 12초)
    if sec < 1:
        return f'{int(sec * 1000)}ms'
    rest = int(round(sec))
    out = []
    for size, unit in ((86400, '일'), (3600, '시간'), (60, '분'), (1, '초')):
        count, rest = divmod(rest, size)
        if count or out or unit == '초':
            out.append(f'{count}{unit}')
    return ' '.join(out)


class QuietHandler(logging.Handler):
    """라이브러리 경고·오류를 종류만 찍는다 — 오류 글에 섞여 나올 수 있는 이용자의 글을 남기지 않는다."""

    def emit(self, record):
        kind = record.exc_info[0].__name__ if record.exc_info and record.exc_info[0] else record.levelname
        say(f'오류 · {record.name}:{record.lineno} · {kind}')


def setup_logging():
    logging.basicConfig(level=logging.WARNING, handlers=[QuietHandler()], force=True)


# ── MCP 요청 처리 ───────────────────────────────────────────────────

async def list_tools(_ctx, _params):
    return types.ListToolsResult(tools=[
        types.Tool(
            name=tool['name'], title=tool['title'], description=tool['description'], input_schema=tool['schema'],
            annotations=types.ToolAnnotations(title=tool['title'], read_only_hint=True, destructive_hint=False,
                                              idempotent_hint=True, open_world_hint=False),
        ) for tool in TOOLS.values()
    ])


async def call_tool(_ctx, params):
    tool = TOOLS.get(params.name)
    if tool is None:
        return reply(f'그런 도구가 없습니다. 쓸 수 있는 도구: {", ".join(TOOLS)}', is_error=True)
    start = time.perf_counter()
    is_error = False
    try:
        # 도구는 계산만 한다. 다른 요청과 상태 확인이 밀리지 않게 스레드에서 돌린다
        text, note = await anyio.to_thread.run_sync(tool['run'], params.arguments or {})
    except tools.InputError as err:
        text, note = str(err), '입력 안내'
    except Exception as err:
        last = err.__traceback__
        while last.tb_next:
            last = last.tb_next
        text = '도다리 서버에서 오류가 났습니다. 같은 입력으로 한 번 더 부르세요.'
        note = f'오류 {type(err).__name__} · {last.tb_frame.f_code.co_name}:{last.tb_lineno}'
        is_error = True
    say(f'{tool["name"]} · {note} · 응답 {len(text):,}자 · {fmt_dur(time.perf_counter() - start)}')
    return reply(text, is_error)


def reply(text, is_error=False):
    return types.CallToolResult(content=[types.TextContent(type='text', text=text)], is_error=is_error)


async def health(_request):
    return JSONResponse({'status': 'ok', 'version': settings.VERSION})


# ── 앱 ──────────────────────────────────────────────────────────

def create_app():
    server = Server(
        settings.SERVER_NAME, version=settings.VERSION, title=settings.SERVER_TITLE, instructions=INSTRUCTIONS,
        website_url=settings.REPO_URL, on_list_tools=list_tools, on_call_tool=call_tool,
    )
    # 장터가 붙이는 주소를 미리 알 수 없어 Host 검사를 끈다. 로그인도 개인 자료도 없는 공개 서버다
    return server.streamable_http_app(
        streamable_http_path=settings.MCP_PATH, json_response=True, stateless_http=True,
        max_request_body_size=settings.MAX_REQUEST_BYTES, host=settings.HOST,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        custom_starlette_routes=[Route(settings.HEALTH_PATH, health)],
    )


def main():
    setup_logging()
    start = time.monotonic()
    say(f'시작 · 도다리 MCP {settings.VERSION} · {settings.HOST}:{settings.SERVER_PORT}{settings.MCP_PATH} · 도구 {len(TOOLS)}개')
    config = uvicorn.Config(create_app(), host=settings.HOST, port=settings.SERVER_PORT, log_config=None,
                            access_log=False, server_header=False)
    # uvicorn 은 정리를 끝낸 뒤 받은 신호를 다시 보낸다. 끝 줄을 찍기 전에 프로세스가 죽지 않게 한다
    signal.signal(signal.SIGTERM, lambda *_: None)
    with contextlib.suppress(KeyboardInterrupt):
        uvicorn.Server(config).run()
    say(f'완료 · 도다리 MCP · 총 소요 {fmt_dur(time.monotonic() - start)}')


if __name__ == '__main__':
    main()
