#!/usr/bin/env bash
set -euo pipefail

: "${PGHOST:=127.0.0.1}" "${PGPORT:=5432}" "${PGUSER:=postgres}" "${PGPASSWORD:=postgres}"
export PGHOST PGPORT PGUSER PGPASSWORD
case "$PGHOST" in 127.0.0.1|localhost|::1) ;; *) echo 'Refusing non-local PostgreSQL host' >&2; exit 2 ;; esac

database="${1:?local disposable database required}"
run_id="${2:?synthetic run id required}"
stage_name="${3:?Research contract name required}"
stage_version="${4:?Research contract version required}"
stage_sha="${5:?Research contract SHA required}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
concurrent_sql="$root/tests/postgres/registry-j2-stage-start-concurrent-call.sql"
if [[ ! "$run_id" =~ ^[0-9a-fA-F-]{36}$ || ! "$stage_sha" =~ ^[0-9a-f]{64}$ ]]; then
  echo 'Invalid synthetic Registry test input' >&2
  exit 2
fi

tmp="$(mktemp -d)"
cleanup() {
  psql -X -v ON_ERROR_STOP=1 -d "$database" \
    -c 'drop trigger if exists orotitan_j2_test_start_delay on public.orotitan_run_stages; drop function if exists public.orotitan_j2_test_start_delay();' >/dev/null 2>&1 || true
  rm -rf "$tmp"
}
trap cleanup EXIT

psql -X -v ON_ERROR_STOP=1 -d "$database" -v run_id="$run_id" <<'SQL' >/dev/null
create or replace function public.orotitan_j2_test_start_delay()
returns trigger language plpgsql as $$
begin
  if current_setting('orotitan.j2_delay_run',true)=new.run_id::text then
    perform pg_sleep(0.8);
  end if;
  return new;
end $$;
create trigger orotitan_j2_test_start_delay
  before insert on public.orotitan_run_stages
  for each row execute function public.orotitan_j2_test_start_delay();
SQL

psql -X -v ON_ERROR_STOP=1 -d "$database" \
  -v run_id="$run_id" -v stage_name="$stage_name" \
  -v stage_version="$stage_version" -v stage_sha="$stage_sha" \
  -f "$concurrent_sql" >"$tmp/1.out" 2>&1 &
first=$!
psql -X -v ON_ERROR_STOP=1 -d "$database" \
  -v run_id="$run_id" -v stage_name="$stage_name" \
  -v stage_version="$stage_version" -v stage_sha="$stage_sha" \
  -f "$concurrent_sql" >"$tmp/2.out" 2>&1 &
second=$!
set +e
wait "$first"; first_status=$?
wait "$second"; second_status=$?
set -e
if ! { [[ "$first_status" == 0 && "$second_status" != 0 ]] ||
       [[ "$second_status" == 0 && "$first_status" != 0 ]]; }; then
  cat "$tmp/1.out" "$tmp/2.out" >&2
  echo 'Expected exactly one concurrent J2 start to win the CAS' >&2
  exit 4
fi
if ! grep -q 'RUN_STATE_VERSION_MISMATCH' "$tmp/1.out" "$tmp/2.out"; then
  cat "$tmp/1.out" "$tmp/2.out" >&2
  echo 'Concurrent loser did not fail on the stale run-state CAS' >&2
  exit 6
fi

psql -X -v ON_ERROR_STOP=1 -d "$database" <<'SQL' >/dev/null
drop trigger orotitan_j2_test_start_delay on public.orotitan_run_stages;
drop function public.orotitan_j2_test_start_delay();
SQL

actual="$(psql -XAt -F '|' -d "$database" -c \
  "select r.run_status,r.current_stage,r.state_version,count(distinct s.stage_code),count(distinct e.event_id),count(distinct snap.snapshot_id) from public.orotitan_runs r left join public.orotitan_run_stages s on s.run_id=r.run_id and s.stage_code='RESEARCH' left join public.orotitan_run_events e on e.run_id=r.run_id and e.event_type='STAGE_STARTED' left join public.research_snapshots snap on snap.dossier_id=r.dossier_id where r.run_id='$run_id'::uuid group by r.run_status,r.current_stage,r.state_version")"
if [[ "$actual" != 'ACTIVE|RESEARCH|3|1|1|0' ]]; then
  echo "Concurrent J2 stage-start readback mismatch: $actual" >&2
  exit 5
fi
echo 'J2 concurrent start CAS: PASS (one winner, one rejected, one stage/event, no snapshot)'
