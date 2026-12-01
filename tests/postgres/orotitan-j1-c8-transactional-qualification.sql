\set ON_ERROR_STOP on
BEGIN;
SET LOCAL ROLE service_role;
SELECT public.orotitan_j1_c8_accept_solo_review_v1(
 'orotitan:c8:decision:j1-rollback-local', :'rollback_review_id'::uuid,
 :'rollback_review_sha', 'ACCEPTER J1 SHADOW EN MODE SOLO',
 'GO_ACCEPT_J1_SOLO_LOCAL_20261201', 'SUPABASE_AUTH',
 '11111111-1111-4111-8111-111111111111'::uuid,
 'https://github.com/robzer13/indice_nexus/blob/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/docs/audits/J1_LOCAL_MATRIX.md',
 'b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e');
ROLLBACK;
DO $rollback_check$
BEGIN
 IF EXISTS(SELECT 1 FROM public.orotitan_j0_c8_decisions_v1
  WHERE decision_key='orotitan:c8:decision:j1-rollback-local') THEN
  RAISE EXCEPTION 'J1_TRANSACTION_ROLLBACK_LEFT_DECISION';
 END IF;
END $rollback_check$;
BEGIN;
SET LOCAL ROLE service_role;
SELECT public.orotitan_j1_c8_accept_solo_review_v1(
 'orotitan:c8:decision:j1-rollback-local', :'rollback_review_id'::uuid,
 :'rollback_review_sha', 'ACCEPTER J1 SHADOW EN MODE SOLO',
 'GO_ACCEPT_J1_SOLO_LOCAL_20261201', 'SUPABASE_AUTH',
 '11111111-1111-4111-8111-111111111111'::uuid,
 'https://github.com/robzer13/indice_nexus/blob/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/docs/audits/J1_LOCAL_MATRIX.md',
 'b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e');
ROLLBACK;
DO $retry_check$
BEGIN
 IF EXISTS(SELECT 1 FROM public.orotitan_j0_c8_decisions_v1
     WHERE decision_key='orotitan:c8:decision:j1-rollback-local') OR
    (SELECT count(*) FROM public.orotitan_runs)<>0 OR
    (SELECT count(*) FROM public.orotitan_run_stages)<>0 OR
    (SELECT count(*) FROM public.orotitan_artifacts)<>0 OR
    (SELECT count(*) FROM public.research_snapshots)<>0 THEN
  RAISE EXCEPTION 'J1_ROLLBACK_RETRY_OR_NO_CASCADE_FAILED';
 END IF;
END $retry_check$;
SELECT 'J1_ROLLBACK_LOCAL_MATRIX_PASS' AS result;
