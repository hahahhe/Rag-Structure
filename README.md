# Local Document RAG

한국어 문서 로컬 검색 + 답변 근거의 원문 위치 추적 RAG 시스템

- 첫 실험 문서: 「공공기관의 안전관리에 관한 지침」(DOCX)
- 사용 방법: 명령줄(CLI) 또는 웹 화면
- [설계 근거와 단계별 세부사항](docs/technical.md)

## 실행 화면

![질문과 답변, 근거를 함께 보여주는 웹 화면](docs/images/web-chat.png)

- 왼쪽: 질문할 문서 선택 (전체 또는 개별)
- 가운데: 질문과 답변. 인용 번호를 누르면 해당 근거로 이동
- 오른쪽: 인용한 근거의 원문과 제목 경로. 인용하지 않은 근거는 접어서 표시

## 구성

| 단계 | 사용 기술 | 모듈 |
| --- | --- | --- |
| 파싱 | Docling (DOCX → JSON·Markdown) | `rag/document_parser.py` |
| 정제·청킹 | 문서 구조(제목·목록·표) 기반 분할 | `rag/clean_blocks.py`, `rag/chunker.py` |
| 규정 메타데이터 | 조·항 위치, 참조 조문, 정의 용어 | `rag/regulation_links.py` |
| 임베딩 | Ollama `qwen3-embedding:0.6b` (1,024차원) | `rag/embedder.py` |
| 저장 | PostgreSQL 17 + pgvector (Docker) | `rag/loader.py`, `rag/schema.sql` |
| 검색 | 질문 임베딩 + 코사인 거리, 후보 20개, 문서 필터 | `rag/retriever.py` |
| 재정렬 | `Qwen/Qwen3-Reranker-0.6B`, 상위 5개 | `rag/reranker.py` |
| 근거 구성 | `[번호]` 근거 묶음, 토큰 예산 4,000 | `rag/context.py` |
| 답변 생성 | Ollama `qwen3.5:9b-q4_K_M`, 인용 확인 | `rag/answer.py` |
| API | FastAPI | `api/` |
| 화면 | React + TypeScript (Vite) | `web/` |

```
rag/          파이프라인 모듈 (python -m rag.<모듈>로 실행)
api/          HTTP API (FastAPI)
web/          화면 (React, TypeScript)
tests/        단위 테스트
eval/         검색 확인용 질문 초안
docs/         기술 문서
data/         원본 문서. 산출물(parsed, cleaned, chunks, embeddings, runs, answers)은 git 제외
```

## 준비

- 필요 환경: Python 3.12, Docker, Ollama, Node.js 22.12 이상 (웹 화면)
- 실행 위치: 저장소 최상위 폴더

```powershell
pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:9b-q4_K_M
```

- Reranker 모델: 첫 실행 때 Hugging Face에서 다운로드 (약 1.2GB)
- GPU 재정렬: CUDA 빌드 torch 별도 설치 (`requirements.txt` 주석 참고). 미설치 시 CPU 사용 (후보 20개에 약 12초)

DB (Docker, 비밀번호는 환경변수로만 전달):

```powershell
$env:POSTGRES_PASSWORD = "<비밀번호>"
docker compose up -d
$env:PGPASSWORD = $env:POSTGRES_PASSWORD
```

## 사용법

문서 인덱싱 (같은 입력으로 재실행해도 중복 없음):

```powershell
python -m rag.document_parser
python -m rag.clean_blocks data/parsed/Guideline.json
python -m rag.chunker data/cleaned/Guideline.blocks.jsonl
python -m rag.regulation_links data/chunks/Guideline.chunks.jsonl
python -m rag.embedder data/chunks/Guideline.chunks.jsonl
python -m rag.loader data/chunks/Guideline.chunks.jsonl
```

질문:

```powershell
python -m rag.answer "날씨가 너무 덥거나 추우면 현장 근로자가 일을 멈추고 쉴 수 있나요?"
```

```
네, 공공기관은 폭염, 한파 등 이상기후가 발생하거나 발생할 우려가 있는 경우에는 현장근로자가
작업을 중지하고 휴식을 취할 수 있도록 하여야 합니다.[1]

출처
[1] 제3장 안전관리 > 제14조(안전조치)  (Reranker 0.992, c0015)
```

- 실행 기록: 질문마다 후보·근거·모델·답변·시간을 `data/answers/answers.jsonl`에 저장 (CLI는 `--no-save`로 끔)
- 중간 단계 확인: `rag.retriever`(검색), `rag.reranker`(재정렬), `rag.context`(근거 묶음)

## API 서버

- 선행 조건: DB와 Ollama 실행, 문서 인덱싱 완료 (웹 화면의 업로드는 미지원)

```powershell
$env:PGPASSWORD = $env:POSTGRES_PASSWORD
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- 문서 목록: `GET /api/documents`
- 질문: `POST /api/ask` (본문: `question`, 선택 `document_ids`. 생략하면 전체 문서)
- 처리 방식: Reranker는 서버 시작 때 로드, 질문은 한 번에 하나씩 처리
- 실행 기록: CLI와 같은 파일에 저장, `document_ids` 추가
- API 명세: `http://127.0.0.1:8000/docs`
- 접속 범위: 로그인이 없으므로 내 PC(127.0.0.1) 전용

## 화면

API 서버를 켠 상태에서 실행 (`http://127.0.0.1:5173`):

```powershell
cd web
npm install
npm run dev
```

- 대화 방식: 질문마다 따로 답변, 새로고침하면 대화 기록 삭제
- API 타입 갱신: `npm run gen:api` (API 서버 실행 필요)
- 테스트와 빌드 확인: `npm test`, `npm run build`

## 테스트

```powershell
python -m unittest discover -s tests -t .
```

- DB 테스트: `RAG_TEST_DSN` 설정 시에만 실행
- 실제 Reranker 모델 테스트: `RAG_TEST_RERANKER=1` 설정 시에만 실행
