#!/usr/bin/env bash
# J1 C8 local-only qualification. The PG server must have no network route.
set -euo pipefail
: "${PGHOST:=127.0.0.1}" "${PGPORT:=5432}" "${PGUSER:=postgres}" "${PGPASSWORD:=postgres}"
export PGHOST PGPORT PGUSER PGPASSWORD
unset PGSERVICE PGSERVICEFILE PGHOSTADDR
case "$PGHOST" in 127.0.0.1|localhost|::1) ;; *) echo 'J1 C8 REFUSED NON-LOCAL POSTGRES' >&2; exit 2;; esac
if [[ "$PGUSER" != postgres ]]; then echo 'J1 C8 REFUSED NON-FIXTURE USER' >&2; exit 2; fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
solo_db="orotitan_j1_solo_$$"
standard_db="orotitan_j1_standard_$$"
preflight_db="orotitan_j1_preflight_$$"
cleanup(){ dropdb --if-exists --force "$solo_db" >/dev/null 2>&1 || true; dropdb --if-exists --force "$standard_db" >/dev/null 2>&1 || true; dropdb --if-exists --force "$preflight_db" >/dev/null 2>&1 || true; }
trap cleanup EXIT

apply_base(){
 local db="$1" file version_num j0_before j0_after skip_j1="${2:-false}"
 createdb "$db"
 version_num="$(psql -XAt -d "$db" -c 'show server_version_num')"
 if ((version_num<170000||version_num>=180000)); then echo "PostgreSQL 17 required, found $version_num" >&2; exit 3; fi
 psql -X -v ON_ERROR_STOP=1 -d "$db" -f "$root/tests/postgres/i1-fixture.sql" >/dev/null
 psql -X -v ON_ERROR_STOP=1 -d "$db" <<'SQL' >/dev/null
create schema if not exists extensions;
alter extension pgcrypto set schema extensions;
grant usage on schema extensions to service_role;
SQL
 for file in \
  20260909_orotitan_equity_i1_identity.sql \
  20260911_orotitan_equity_i3_snapshot_persistence.sql \
  20260914_orotitan_registry_v1_1_core.sql \
  20260914_orotitan_registry_v1_2_guards_rls.sql \
  20260914_orotitan_registry_v1_3_rpcs.sql \
  20260914_orotitan_registry_v1_4_manifest_authority.sql \
  20260914_orotitan_registry_v1_5_contract_pin_guards.sql \
  20260920_orotitan_registry_v1_6_checkpoint_output_revalidation.sql \
  20260920_orotitan_registry_v1_7_final_output_rebinding.sql \
  20260920_orotitan_registry_v1_8_manifest_persistence_receipt_integrity.sql \
  20260920203621_orotitan_registry_bundle_persistence_integrity.sql \
  20260920_orotitan_registry_v1_9_attestation_idempotency_fix.sql \
  20260921_orotitan_registry_v1_10_methodology_successor_cas.sql \
  20260921_orotitan_registry_v1_11_persistence_attestation_authority_repair.sql \
  20260923_orotitan_registry_v1_12_valuation_date_alignment_successor.sql \
  20261031_orotitan_runfactory_j0_control_tower_shadow.sql \
  20261031_orotitan_j0_c8_human_acceptance_shadow.sql \
  20261031_orotitan_j0_c8_gate_event_serialization_shadow.sql \
  20261031_orotitan_j0_c8_per_milestone_authority_shadow.sql \
  20261031211508_orotitan_j0_c8_shadow_independent_reviewer_generic_authority_v1_1.sql \
  20261105_orotitan_j0_c8_solo_owner_attestation_shadow.sql; do
  psql -X -v ON_ERROR_STOP=1 -d "$db" -f "$root/migrations/$file" >/dev/null
 done
 if [[ "$skip_j1" == "true" ]]; then return 0; fi
 j0_before="$(psql -XAt -v ON_ERROR_STOP=1 -d "$db" -c "
  SELECT md5(COALESCE(string_agg(oid::regprocedure::text||E'\\n'||
   pg_get_functiondef(oid)||COALESCE(proacl::text,''),E'\\n'
   ORDER BY oid::regprocedure::text),''))
  FROM pg_proc WHERE pronamespace='public'::regnamespace
   AND proname LIKE 'orotitan_j0_c8_%'")"
 psql -X -v ON_ERROR_STOP=1 -d "$db" \
  -f "$root/migrations/20261201_orotitan_j1_c8_solo_owner_attestation_v1_1.sql" >/dev/null
 j0_after="$(psql -XAt -v ON_ERROR_STOP=1 -d "$db" -c "
  SELECT md5(COALESCE(string_agg(oid::regprocedure::text||E'\\n'||
   pg_get_functiondef(oid)||COALESCE(proacl::text,''),E'\\n'
   ORDER BY oid::regprocedure::text),''))
  FROM pg_proc WHERE pronamespace='public'::regnamespace
   AND proname LIKE 'orotitan_j0_c8_%'")"
 if [[ "$j0_before" != "$j0_after" ]]; then
  echo "J1 migration changed historical J0 C8 RPC definitions: $j0_before != $j0_after" >&2
  exit 7
 fi
 psql -X -v ON_ERROR_STOP=1 -d "$db" \
  -f "$root/tests/postgres/orotitan-j0-c8-protections-verify.sql" >/dev/null
}

# A pre-existing legacy J1 review has no technical-review trace. The additive
# candidate must reject it atomically before installation and preserve the DB.
apply_base "$preflight_db" true
psql -X -v ON_ERROR_STOP=1 -d "$preflight_db" <<'SQL' >/dev/null
SET ROLE service_role;
DO $legacy_j1_review$
DECLARE i integer;x jsonb;ids uuid[];prepared jsonb;
 audit_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('b',40)||'/docs/audits/J1_LEGACY_LOCAL.md';
BEGIN
 FOR i IN 1..7 LOOP
  x:=public.orotitan_j0_record_event_v1('orotitan:j0:j1-legacy-preflight-'||i,'J1',
   'EVIDENCE_RECORDED','Local synthetic legacy J1 C'||i,'test:j1-legacy-c'||i,NULL,
   jsonb_build_object('criterionIndex',i,'source','LOCAL_SYNTHETIC'));
 END LOOP;
 SELECT array_agg(event_id ORDER BY (operator_details->>'criterionIndex')::integer)
 INTO ids FROM public.orotitan_j0_events_v1
 WHERE milestone_code='J1' AND operator_details->>'source'='LOCAL_SYNTHETIC';
 prepared:=public.orotitan_j0_c8_prepare_review_v1('orotitan:c8:review:j1-legacy-preflight',
  'J1',audit_ref,repeat('d',64),'Legacy local reviewer',ids);
 IF prepared->>'status'<>'PREPARED' THEN
  RAISE EXCEPTION 'J1_LEGACY_REVIEW_FIXTURE_FAILED';END IF;
END $legacy_j1_review$;
RESET ROLE;
SQL
preflight_log="/tmp/orotitan-j1-migration-preflight-$$.log"
if psql -X -v ON_ERROR_STOP=1 -d "$preflight_db" \
 -f "$root/migrations/20261201_orotitan_j1_c8_solo_owner_attestation_v1_1.sql" \
 >"$preflight_log" 2>&1; then
 echo 'J1 migration failed to refuse legacy review without technical metadata' >&2
 exit 8
fi
if ! grep -q 'J1_C8_SOLO_MIGRATION_REQUIRES_NO_EXISTING_J1_REVIEW' "$preflight_log"; then
 echo 'J1 migration failed outside the expected safe preflight refusal' >&2
 tail -n 40 "$preflight_log" >&2
 exit 9
fi
psql -XqAt -v ON_ERROR_STOP=1 -d "$preflight_db" <<'SQL' >/dev/null
DO $preflight_rollback$
BEGIN
 IF EXISTS(SELECT 1 FROM information_schema.columns
  WHERE table_schema='public' AND table_name='orotitan_j0_c8_acceptance_control_v1'
   AND column_name='solo_j1_owner_enabled') OR
    (SELECT count(*) FROM public.orotitan_j0_c8_reviews_v1
     WHERE review_key='orotitan:c8:review:j1-legacy-preflight')<>1 OR
    (SELECT count(*) FROM public.orotitan_runs)<>0 OR
    (SELECT count(*) FROM public.orotitan_run_stages)<>0 OR
    (SELECT count(*) FROM public.orotitan_artifacts)<>0 OR
    (SELECT count(*) FROM public.research_snapshots)<>0 THEN
  RAISE EXCEPTION 'J1_MIGRATION_PREFLIGHT_ROLLBACK_OR_NO_CASCADE_FAILED';
 END IF;
END $preflight_rollback$;
SQL
echo 'J1 migration existing-review preflight + atomic rollback: PASS'

apply_base "$solo_db"
psql -X -v ON_ERROR_STOP=1 -d "$solo_db" \
 -f "$root/tests/postgres/orotitan-j1-c8-null-constraints.sql"
solo_context="$(psql -XqAt -F '|' -v ON_ERROR_STOP=1 -d "$solo_db" \
  -f "$root/tests/postgres/orotitan-j1-c8-solo-owner-matrix.sql")"
IFS='|' read -r solo_review_id solo_review_sha rollback_review_id rollback_review_sha <<<"$solo_context"
if [[ ! "$solo_review_id" =~ ^[0-9a-f-]{36}$ || ! "$solo_review_sha" =~ ^[0-9a-f]{64}$ ||
      ! "$rollback_review_id" =~ ^[0-9a-f-]{36}$ || ! "$rollback_review_sha" =~ ^[0-9a-f]{64}$ ]]; then
 echo "Could not parse local review context: $solo_context" >&2; exit 4
fi
psql -Xq -v ON_ERROR_STOP=1 -v rollback_review_id="$rollback_review_id" \
 -v rollback_review_sha="$rollback_review_sha" -d "$solo_db" \
 -f "$root/tests/postgres/orotitan-j1-c8-transactional-qualification.sql"
psql -X -v ON_ERROR_STOP=1 -d "$solo_db" <<'SQL' >/dev/null
CREATE FUNCTION public.orotitan_j1_test_concurrent_insert_delay_v1()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 IF NEW.decision_key='orotitan:c8:decision:j1-concurrent-local'
 THEN PERFORM pg_catalog.pg_sleep(2);END IF;
 RETURN NEW;
END $$;
CREATE TRIGGER orotitan_j1_test_concurrent_insert_delay_v1
 BEFORE INSERT ON public.orotitan_j0_c8_decisions_v1
 FOR EACH ROW EXECUTE FUNCTION public.orotitan_j1_test_concurrent_insert_delay_v1();
SQL
concurrent_args=(-XqAt -v ON_ERROR_STOP=1 -v review_id="$solo_review_id" \
 -v review_sha="$solo_review_sha" -d "$solo_db" \
 -f "$root/tests/postgres/orotitan-j1-c8-concurrent-acceptance.sql")
psql "${concurrent_args[@]}" > /tmp/orotitan-j1-concurrent-a.out 2>&1 & concurrent_a=$!
sleep 0.15
psql "${concurrent_args[@]}" > /tmp/orotitan-j1-concurrent-b.out 2>&1 & concurrent_b=$!
if wait "$concurrent_a"; then status_a=0; else status_a=$?; fi
if wait "$concurrent_b"; then status_b=0; else status_b=$?; fi
if ((status_a!=0||status_b!=0)); then
 echo 'J1 concurrent acceptance session failed:' >&2
 tail -n 40 /tmp/orotitan-j1-concurrent-a.out /tmp/orotitan-j1-concurrent-b.out >&2
 exit 5
fi
outcomes="$(grep -hoE '"status": "(ACCEPTED|REPLAYED)"' \
 /tmp/orotitan-j1-concurrent-a.out /tmp/orotitan-j1-concurrent-b.out | cut -d '"' -f 4 | sort)"
if [[ "$outcomes" != $'ACCEPTED\nREPLAYED' ]]; then
 echo "Expected one ACCEPTED and one REPLAYED concurrent result, got: $outcomes" >&2
 tail -n 40 /tmp/orotitan-j1-concurrent-a.out /tmp/orotitan-j1-concurrent-b.out >&2
 exit 6
fi
psql -Xq -v ON_ERROR_STOP=1 -d "$solo_db" <<'SQL'
DO $concurrency_check$
BEGIN
 IF (SELECT count(*) FROM public.orotitan_j0_c8_decisions_v1
     WHERE decision_key='orotitan:c8:decision:j1-concurrent-local')<>1 OR
    (SELECT count(*) FROM public.orotitan_runs)<>0 OR
    (SELECT count(*) FROM public.orotitan_run_stages)<>0 OR
    (SELECT count(*) FROM public.orotitan_artifacts)<>0 OR
    (SELECT count(*) FROM public.research_snapshots)<>0 THEN
  RAISE EXCEPTION 'J1_CONCURRENT_DECISION_OR_NO_CASCADE_FAILED';
 END IF;
END $concurrency_check$;
SQL
apply_base "$standard_db"
psql -X -v ON_ERROR_STOP=1 -d "$standard_db" -f "$root/tests/postgres/orotitan-j1-c8-standard-two-person.sql"
echo 'J1 C8 SOLO_OWNER + STANDARD_TWO_PERSON + rollback + concurrent acceptance PostgreSQL 17 local matrices: PASS'
