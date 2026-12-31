"""Dodari MCP server — Streamable HTTP (/mcp), stateless.

No outbound connections, no database, no file storage. Logs keep only the tool name, character counts and time taken,
never the user's text.
Run: python server.py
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
    'Translates text with Dodari. Steps: get the guide with get_translation_guide, split the text with split_text, '
    'translate every item yourself, then check it and get the finished version with finish_translation. '
    'For a whole book (EPUB, PDF, long TXT), translate_whole_book introduces the open-source program Dodari Translator.'
)


# ── Logs ─────────────────────────────────────────────────────────

def say(line):
    print(f'[{datetime.now(settings.LOG_TIMEZONE):%H:%M:%S}] {line}', flush=True)


def fmt_dur(sec):
    # Write a duration in units that fit its size (320ms · 42s · 3m 12s · 1d 2h 3m 12s)
    if sec < 1:
        return f'{int(sec * 1000)}ms'
    rest = int(round(sec))
    out = []
    for size, unit in ((86400, 'd'), (3600, 'h'), (60, 'm'), (1, 's')):
        count, rest = divmod(rest, size)
        if count or out or unit == 's':
            out.append(f'{count}{unit}')
    return ' '.join(out)


class QuietHandler(logging.Handler):
    """Print only the kind of a library warning or error, so user text that may appear in an error message is not kept."""

    def emit(self, record):
        kind = record.exc_info[0].__name__ if record.exc_info and record.exc_info[0] else record.levelname
        say(f'error · {record.name}:{record.lineno} · {kind}')


def setup_logging():
    logging.basicConfig(level=logging.WARNING, handlers=[QuietHandler()], force=True)


# ── Handling MCP requests ───────────────────────────────────────────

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
        return reply(f'There is no such tool. Available tools: {", ".join(TOOLS)}', is_error=True)
    start = time.perf_counter()
    is_error = False
    try:
        # Tools only compute. Run them in a thread so other requests and health checks are not held up
        text, note = await anyio.to_thread.run_sync(tool['run'], params.arguments or {})
    except tools.InputError as err:
        text, note = str(err), 'input guidance'
    except Exception as err:
        last = err.__traceback__
        while last.tb_next:
            last = last.tb_next
        text = 'An error occurred on the Dodari server. Call once more with the same input.'
        note = f'error {type(err).__name__} · {last.tb_frame.f_code.co_name}:{last.tb_lineno}'
        is_error = True
    say(f'{tool["name"]} · {note} · response {len(text):,} chars · {fmt_dur(time.perf_counter() - start)}')
    return reply(text, is_error)


def reply(text, is_error=False):
    return types.CallToolResult(content=[types.TextContent(type='text', text=text)], is_error=is_error)


async def health(_request):
    return JSONResponse({'status': 'ok', 'version': settings.VERSION})


# ── App ─────────────────────────────────────────────────────────

def create_app():
    server = Server(
        settings.SERVER_NAME, version=settings.VERSION, title=settings.SERVER_TITLE, instructions=INSTRUCTIONS,
        website_url=settings.REPO_URL, on_list_tools=list_tools, on_call_tool=call_tool,
    )
    # The address a marketplace serves this under cannot be known in advance, so the Host check is off.
    # This is a public server with no login and no personal data
    return server.streamable_http_app(
        streamable_http_path=settings.MCP_PATH, json_response=True, stateless_http=True,
        max_request_body_size=settings.MAX_REQUEST_BYTES, host=settings.HOST,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        custom_starlette_routes=[Route(settings.HEALTH_PATH, health)],
    )


def main():
    setup_logging()
    start = time.monotonic()
    say(f'start · Dodari MCP {settings.VERSION} · {settings.HOST}:{settings.SERVER_PORT}{settings.MCP_PATH} · '
        f'{len(TOOLS)} tools')
    config = uvicorn.Config(create_app(), host=settings.HOST, port=settings.SERVER_PORT, log_config=None,
                            access_log=False, server_header=False)
    # uvicorn re-sends the signal it received once it has cleaned up. Keep the process alive until the last line is printed
    signal.signal(signal.SIGTERM, lambda *_: None)
    with contextlib.suppress(KeyboardInterrupt):
        uvicorn.Server(config).run()
    say(f'done · Dodari MCP · total {fmt_dur(time.monotonic() - start)}')


if __name__ == '__main__':
    main()
