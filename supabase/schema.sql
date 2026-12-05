-- =====================================================================
-- NewsApp database schema
--
-- Run this ONCE in Supabase:
--   Dashboard -> SQL Editor -> New query -> paste everything -> Run
--
-- It is safe to re-run (everything is "if not exists" / "or replace").
-- =====================================================================

-- pgvector: lets Postgres store embeddings and compare them.
create extension if not exists vector with schema extensions;


-- ---------------------------------------------------------------------
-- Table
-- ---------------------------------------------------------------------
create table if not exists public.articles (
  id              uuid        primary key default gen_random_uuid(),
  title           text        not null,
  summary         text        not null,
  link            text        not null unique,   -- also prevents re-inserting the same URL
  image           text,
  source          text        not null,
  category        text[]      not null default '{}',
  published_at    timestamptz,                   -- when the publisher released it
  created_at      timestamptz not null default now(),  -- when we stored it

  -- all-MiniLM-L6-v2 produces 384-dimensional vectors
  embedding       extensions.vector(384) not null,  -- title + summary
  title_embedding extensions.vector(384) not null   -- title only (cheap early duplicate check)
);

create index if not exists articles_created_at_idx
  on public.articles (created_at desc);

create index if not exists articles_category_idx
  on public.articles using gin (category);

-- NOTE: no vector (HNSW/IVFFlat) index on purpose. Duplicate checks only look
-- at the last few days of articles (a few hundred rows), where an exact scan is
-- instant and, unlike an approximate index, can never miss a match.


-- ---------------------------------------------------------------------
-- Security
--
-- The React app talks to Supabase directly with the public "anon" key, so:
--   * Row Level Security is on, and anon may only READ rows.
--   * There is no insert/update/delete policy -> the public key cannot write.
--   * anon can only read the columns the UI needs (never the embeddings).
-- The cron job uses the secret service key, which bypasses RLS.
-- ---------------------------------------------------------------------
alter table public.articles enable row level security;

drop policy if exists "Public can read articles" on public.articles;
create policy "Public can read articles"
  on public.articles
  for select
  to anon, authenticated
  using (true);

revoke all on public.articles from anon, authenticated;
grant select (id, title, summary, link, image, source, category, published_at, created_at)
  on public.articles to anon, authenticated;

-- The backend (service role) gets full access. Supabase usually grants this by
-- default; stating it explicitly keeps this script self-contained.
grant all on public.articles to service_role;


-- ---------------------------------------------------------------------
-- Duplicate detection
--
-- Returns the single most similar recent article if its cosine similarity is
-- above the threshold, otherwise returns no rows.
--   use_title = true  -> compare against title_embedding (cheap, runs first)
--   use_title = false -> compare against embedding (title + summary)
-- ---------------------------------------------------------------------
create or replace function public.match_similar_articles(
  query_embedding      extensions.vector(384),
  similarity_threshold double precision default 0.85,
  lookback_days        integer          default 7,
  use_title            boolean          default false
)
returns table (id uuid, title text, similarity double precision)
language sql
stable
set search_path = public, extensions
as $$
  select m.id, m.title, m.similarity
  from (
    select
      a.id,
      a.title,
      1 - (
        case when use_title then a.title_embedding else a.embedding end
        <=> query_embedding
      ) as similarity
    from public.articles a
    where a.created_at > now() - make_interval(days => lookback_days)
  ) m
  where m.similarity > similarity_threshold
  order by m.similarity desc
  limit 1;
$$;

-- Only the backend (service role) may call it.
revoke execute on function public.match_similar_articles(extensions.vector, double precision, integer, boolean)
  from public, anon, authenticated;
grant execute on function public.match_similar_articles(extensions.vector, double precision, integer, boolean)
  to service_role;
