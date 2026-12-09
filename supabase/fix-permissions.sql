-- PulseGuard: fix "permission denied" errors when saving or loading history.
-- Run this in Supabase > SQL Editor, in the same project as the website's URL.

-- 1. Check the current state (run this first, then the fix below if a value is false)
select
  has_table_privilege('authenticated', 'public.scan_records', 'select') as can_read,
  has_table_privilege('authenticated', 'public.scan_records', 'insert') as can_save,
  has_table_privilege('authenticated', 'public.scan_records', 'delete') as can_delete;

select policyname, cmd from pg_policies where tablename = 'scan_records';
-- Expected: 3 policies (select, insert, delete)

-- 2. Grant the logged-in role access to the table (safe to run more than once)
grant select, insert, delete on public.scan_records to authenticated;

-- 3. Check again: all three values should now be true
select
  has_table_privilege('authenticated', 'public.scan_records', 'select') as can_read,
  has_table_privilege('authenticated', 'public.scan_records', 'insert') as can_save,
  has_table_privilege('authenticated', 'public.scan_records', 'delete') as can_delete;
