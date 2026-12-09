-- PulseGuard: saved measurements, one row per scan, visible only to its owner.
-- Run this once in Supabase > SQL Editor.
-- If the mobile app already has a table for scans, use the same name in js/core/config.js.

create table if not exists public.scan_records (
  id            uuid primary key default gen_random_uuid(),
  user_id       uuid not null references auth.users (id) on delete cascade,
  created_at    timestamptz not null default now(),
  mode          text not null check (mode in ('face', 'finger', 'upload')),
  accepted      boolean not null default false,
  bpm           numeric,
  quality_label text,
  result        jsonb not null default '{}'::jsonb
);

create index if not exists scan_records_user_created
  on public.scan_records (user_id, created_at desc);

-- Row-level security: each user can only read, add and delete their own rows
alter table public.scan_records enable row level security;

create policy "Users read their own scans"
  on public.scan_records for select
  using (auth.uid() = user_id);

create policy "Users save their own scans"
  on public.scan_records for insert
  with check (auth.uid() = user_id);

create policy "Users delete their own scans"
  on public.scan_records for delete
  using (auth.uid() = user_id);
