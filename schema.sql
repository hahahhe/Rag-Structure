-- Local Document RAG 스키마. loader.py가 적재 전에 매번 실행하므로 여러 번 실행해도 안전해야 한다.
-- 문서 이름 단위의 documents 테이블은 개정본 메타데이터(revision)를 만든 뒤 추가한다.

-- 테스트가 별도 스키마를 쓰더라도 확장은 public에 둔다(스키마를 지울 때 확장이 같이 지워지지 않게).
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

-- 원본 파일 하나 = 개정본 하나
CREATE TABLE IF NOT EXISTS document_revisions (
    document_id   text PRIMARY KEY,               -- 원본 파일 SHA-256
    source_file   text NOT NULL,
    source_bytes  bigint NOT NULL,
    registered_at timestamptz NOT NULL DEFAULT now()
);

-- 청크 파일 하나 = 실행 하나. 같은 청크 파일을 다시 적재하면 같은 run_id가 된다.
CREATE TABLE IF NOT EXISTS index_runs (
    run_id      text PRIMARY KEY,                 -- chunks.jsonl 내용의 SHA-256
    document_id text NOT NULL REFERENCES document_revisions,
    parse_id    text NOT NULL,                    -- Docling 변환 결과 해시
    chunks_file text NOT NULL,
    parse_run   jsonb NOT NULL,                   -- run.json(도구 버전, 요소 통계 등)
    chunk_count integer NOT NULL,
    status      text NOT NULL CHECK (status IN ('loading', 'ready')),
    created_at  timestamptz NOT NULL DEFAULT now(),
    ready_at    timestamptz
);

CREATE TABLE IF NOT EXISTS chunks (
    run_id            text NOT NULL REFERENCES index_runs ON DELETE CASCADE,
    chunk_id          text NOT NULL,
    ord               integer NOT NULL,
    content_type      text NOT NULL,              -- text | table
    section_path      text[] NOT NULL,
    parent_id         text,
    previous_chunk_id text,
    next_chunk_id     text,
    caption           text,
    text              text NOT NULL,
    embedding_text    text NOT NULL,
    token_count       integer NOT NULL,           -- 약칭 치환 전 토큰 수
    split_methods     text[] NOT NULL,
    source            jsonb NOT NULL,             -- block_ids, ranges(clean_text 위치)
    regulation        jsonb,                      -- address, references, defines, term_uses. 규정 문서가 아니면 NULL
    PRIMARY KEY (run_id, chunk_id),
    UNIQUE (run_id, ord)
);

-- 벡터 차원을 열 타입에 고정하지 않아 다른 차원의 모델도 같은 테이블에 넣을 수 있다.
-- 대신 CHECK로 dimensions 열과 실제 차원을 맞춘다. 근사 인덱스가 필요해지면
-- CREATE INDEX ... USING hnsw ((embedding::vector(1024)) vector_cosine_ops) WHERE dimensions = 1024
-- 처럼 차원별 부분 인덱스로 만든다.
CREATE TABLE IF NOT EXISTS chunk_embeddings (
    run_id       text NOT NULL,
    chunk_id     text NOT NULL,
    model        text NOT NULL,
    model_digest text NOT NULL,
    dimensions   integer NOT NULL,
    input_format text NOT NULL,
    input_hash   text NOT NULL,                   -- embedding_text의 SHA-256
    embedding    public.vector NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, chunk_id, model_digest, dimensions, input_format),
    FOREIGN KEY (run_id, chunk_id) REFERENCES chunks ON DELETE CASCADE,
    CHECK (public.vector_dims(embedding) = dimensions)
);

-- 참조는 도착 청크마다 한 행(못 찾았거나 외부 참조면 to_chunk_id NULL),
-- 정의 용어 사용은 사용 위치마다 한 행(도착 = 정의가 있는 청크).
CREATE TABLE IF NOT EXISTS chunk_links (
    link_id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id        text NOT NULL,
    from_chunk_id text NOT NULL,
    link_type     text NOT NULL CHECK (link_type IN ('reference', 'term_use')),
    to_chunk_id   text,
    raw           text NOT NULL,                  -- 원문 표현
    start_offset  integer NOT NULL,               -- 출발 청크 text 안의 위치
    end_offset    integer NOT NULL,
    detail        jsonb NOT NULL,                 -- reference 또는 term_use 원본
    FOREIGN KEY (run_id, from_chunk_id) REFERENCES chunks ON DELETE CASCADE,
    FOREIGN KEY (run_id, to_chunk_id) REFERENCES chunks ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS chunk_links_from ON chunk_links (run_id, from_chunk_id);
CREATE INDEX IF NOT EXISTS chunk_links_to ON chunk_links (run_id, to_chunk_id);
