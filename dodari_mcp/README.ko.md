# 도다리 Dodari MCP

도다리2는 EPUB, PDF, TXT 문서를 장르와 문맥에 맞게 번역하는 다국어 번역기입니다.
이 폴더는 클로드·ChatGPT·Codex에 붙여 쓰는 도다리입니다. 앱은 [도다리](https://github.com/vEduardovich/dodari)에 있습니다.

## 도구

| 도구 | 하는 일 |
| --- | --- |
| `get_translation_guide` 번역 지침 받기 | 언어, 장르, 말투에 맞는 도다리 번역 지침. 용어집을 넣을 수 있음 |
| `split_text` 글 나누기 | 글을 번호 붙은 항목으로 나눔 |
| `finish_translation` 번역 마무리 | 빠지거나 빈 항목의 번호를 알려 주고, 모두 맞으면 `번역문`과 `번역문(원문)`을 만듦 |
| `translate_whole_book` 책 한 권 번역하기 | EPUB·PDF·긴 TXT 책 한 권을 번역하는 공개 프로그램 도다리 번역(Dodari) 소개 |

- 번역은 대화 중인 AI가 합니다. 서버는 AI 모델을 부르지 않습니다.
- `한국어` · `영어` · `일본어` · `중국어` · `프랑스어` · `이탈리아어` · `네덜란드어` · `덴마크어` · `스웨덴어` · `노르웨이어` · `아랍어` · `페르시아어` 교차 번역 가능
- 장르: IT 및 엔지니어링, 문학 및 소설, 인문 및 사회과학, 비즈니스 및 경제, 영상 및 대본, 일반 문서
- 말투: 서술체 (~다), 경어체 (~합니다)

## 연결하기

도다리 MCP 주소는 `https://finpin.himion.com/dodari/mcp`입니다. 내 컴퓨터에서 띄웠으면 `http://127.0.0.1:8000/mcp`입니다.

- **Claude Code**

  ```bash
  claude mcp add --transport http dodari https://finpin.himion.com/dodari/mcp
  ```

- **Codex**

  ```bash
  codex mcp add dodari --url https://finpin.himion.com/dodari/mcp
  ```

- **Claude 앱·웹**: 설정의 커넥터에서 커스텀 커넥터로 `https://finpin.himion.com/dodari/mcp`를 추가합니다.

연결한 뒤에는 글을 붙여 넣고 번역해 달라고 하면 됩니다.

```
이 글을 도다리로 한국어 소설처럼 번역해줘
```

## 서버 띄우기

```bash
docker build -t dodari-mcp .
docker run -p 8000:8000 dodari-mcp
```

도커 없이 띄우려면 Python 3.12에서 실행합니다.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python server.py
```

- MCP 주소는 `/mcp`, 상태 확인 주소는 `/health`입니다.
- 포트는 `DODARI_MCP_PORT`(기본 8000), 받을 주소는 `DODARI_MCP_HOST`(기본 0.0.0.0) 환경변수로 바꿉니다. 나머지 값은 `settings.py`에 있습니다.
- 시험: `.venv/bin/python -m unittest discover tests`

## 이용자의 글

밖으로 나가는 연결, 데이터베이스, 파일 저장이 없습니다. 요청을 처리하고 나면 글이 남지 않습니다. 로그에는 도구 이름, 글자 수, 걸린 시간만 남습니다.

## 파일

| 파일 | 내용 |
| --- | --- |
| `server.py` | MCP 연결 |
| `tools.py` | 도구 네 개의 입구 |
| `settings.py` | 바꿀 수 있는 값 |
| `dodari_core.py` | 도다리에서 가져온 번역 기능. 자동으로 만들므로 직접 고치지 않음 |

## English

Dodari is an open-source translator for whole books and documents. This MCP server brings Dodari's translation instructions to Claude, ChatGPT and Codex. Your own AI does the translating. The server gives it the instructions for the language, genre and tone, splits the text into numbered items, reports missing or empty items, and puts the translation and the original together.

- Connect from Claude Code: `claude mcp add --transport http dodari https://finpin.himion.com/dodari/mcp`
- Connect from Codex: `codex mcp add dodari --url https://finpin.himion.com/dodari/mcp`
- The server calls no AI model, opens no outbound connection, and stores nothing. Logs hold only the tool name, character counts and timing.
- For whole EPUB, PDF or long TXT files, use the [Dodari app](https://github.com/vEduardovich/dodari).

## License

Apache License 2.0. [LICENSE](./LICENSE)
