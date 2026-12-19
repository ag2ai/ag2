-- Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
-- SPDX-License-Identifier: Apache-2.0

-- Run once in the Supabase SQL editor. Only public RPCs are exposed by the Data API.
begin;
create schema ag2_knowledge;
revoke all on schema ag2_knowledge from public;
grant usage on schema ag2_knowledge to authenticated, service_role;

create table ag2_knowledge.entries (
    owner_id text not null default coalesce(auth.uid()::text, current_user),
    namespace text collate "C" not null,
    path text collate "C" not null,
    content bytea not null,
    version bigint generated always as identity,
    primary key (owner_id, namespace, path)
);
alter table ag2_knowledge.entries enable row level security;
create policy own_entries on ag2_knowledge.entries for all to authenticated
    using (owner_id = (select auth.uid())::text)
    with check (owner_id = (select auth.uid())::text);
grant select, insert, update, delete on ag2_knowledge.entries to authenticated, service_role;

-- Explicit owner predicates also isolate server writes: service_role bypasses RLS.
create function public.ag2_knowledge_put(
    p_namespace text, p_path text, p_data text, p_append boolean
) returns bigint language sql security invoker set search_path = '' as $$
    insert into ag2_knowledge.entries as e (namespace, path, content)
    values (p_namespace, p_path, decode(p_data, 'base64'))
    on conflict (owner_id, namespace, path) do update
        set content = case when p_append then e.content || excluded.content else excluded.content end,
            version = default
    returning octet_length(e.content) - octet_length(decode(p_data, 'base64'));
$$;

create function public.ag2_knowledge_read(
    p_namespace text, p_path text, p_start bigint default 0, p_end bigint default null
) returns text language sql stable security invoker set search_path = '' as $$
    select encode(substr(content, least(p_start, octet_length(content))::int + 1,
        greatest(0, least(p_end, octet_length(content)) - p_start)::int), 'base64')
    from ag2_knowledge.entries
    where owner_id = coalesce(auth.uid()::text, current_user)
      and namespace = p_namespace and path = p_path;
$$;

create function public.ag2_knowledge_exists(p_namespace text, p_path text)
returns boolean language sql stable security invoker set search_path = '' as $$
    select exists (
        select from ag2_knowledge.entries
        where owner_id = coalesce(auth.uid()::text, current_user)
          and namespace = p_namespace
          and (path = p_path or starts_with(path, rtrim(p_path, '/') || '/'))
    );
$$;

create function public.ag2_knowledge_delete(p_namespace text, p_path text)
returns void language sql security invoker set search_path = '' as $$
    delete from ag2_knowledge.entries
    where owner_id = coalesce(auth.uid()::text, current_user)
      and namespace = p_namespace
      and (path = p_path or starts_with(path, rtrim(p_path, '/') || '/'));
$$;

create function public.ag2_knowledge_versions(p_namespace text, p_path text, p_after text)
returns jsonb language sql stable security invoker set search_path = '' as $$
    select coalesce(jsonb_agg(jsonb_build_array(path, version) order by path), '[]'::jsonb)
    from (
        select path, version from ag2_knowledge.entries
        where owner_id = coalesce(auth.uid()::text, current_user)
          and namespace = p_namespace and path > p_after
          and (path = p_path or starts_with(path, rtrim(p_path, '/') || '/'))
        order by path limit 256
    ) page;
$$;

-- Supabase grants function execution by default, including to anon.
revoke execute on function public.ag2_knowledge_put, public.ag2_knowledge_read,
    public.ag2_knowledge_exists, public.ag2_knowledge_delete, public.ag2_knowledge_versions
    from public, anon;
grant execute on function public.ag2_knowledge_put, public.ag2_knowledge_read,
    public.ag2_knowledge_exists, public.ag2_knowledge_delete, public.ag2_knowledge_versions
    to authenticated, service_role;
commit;
