\set ON_ERROR_STOP on
SET ROLE service_role;
DO $standard_prepare$
DECLARE i integer;x jsonb;ids uuid[]:='{}'::uuid[];prepared jsonb;replay jsonb;
 reviewer text:='Independent local reviewer';
 audit_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('b',40)||'/docs/audits/J1_STANDARD_LOCAL.md';
 audit_sha text:=repeat('d',64);
 technical_review jsonb:=jsonb_build_object('author','Synthetic technical reviewer',
  'implementationAuthor','Synthetic local test implementer',
  'aiAssistance','Synthetic local test: AI reviewer disclosure; no human approval.',
  'method','Read only synthetic source and PostgreSQL test review.',
  'findings','Synthetic fixture structure and governance checks were examined.',
  'limitations','Every event and report reference is a local synthetic fixture.',
  'blockers','NONE','conclusion','CONCLUSIVE',
  'reportRef','https://github.com/robzer13/indice_nexus/blob/'||repeat('c',40)||'/docs/audits/J1_LOCAL_TECHNICAL_REVIEW.md',
  'reportSha256',repeat('e',64));
BEGIN
 IF (SELECT count(*) FROM public.orotitan_j0_c8_acceptance_control_v1
     WHERE lock_name='GLOBAL_SHADOW' AND (enabled OR solo_owner_enabled OR solo_j1_owner_enabled))<>0
 THEN RAISE EXCEPTION 'J1_STANDARD_TEST_START_LOCKS_NOT_CLOSED';END IF;
 FOR i IN 1..7 LOOP
  x:=public.orotitan_j0_record_event_v1('orotitan:j0:j1-standard-proof-'||i,'J1',
   'EVIDENCE_RECORDED','Local synthetic J1 standard C'||i,'test:j1-standard-c'||i,NULL,
   jsonb_build_object('criterionIndex',i,'source','LOCAL_SYNTHETIC'));
  IF x->>'status'<>'CREATED' THEN RAISE EXCEPTION 'J1_STANDARD_PROOF_FIXTURE_FAILED';END IF;
 END LOOP;
 SELECT array_agg(event_id ORDER BY (operator_details->>'criterionIndex')::integer)
 INTO ids FROM public.orotitan_j0_events_v1
 WHERE milestone_code='J1' AND operator_details->>'source'='LOCAL_SYNTHETIC';
 prepared:=public.orotitan_j1_c8_prepare_standard_review_v1('orotitan:c8:review:j1-standard-local',
  audit_ref,audit_sha,reviewer,ids,technical_review);
 replay:=public.orotitan_j1_c8_prepare_standard_review_v1('orotitan:c8:review:j1-standard-local',
  audit_ref,audit_sha,reviewer,ids,technical_review);
 IF prepared->>'status'<>'PREPARED' OR prepared->>'accepted'<>'false' OR
    replay->>'status'<>'REPLAYED' OR replay->>'reviewId'<>prepared->>'reviewId' OR
    prepared->>'governanceMode'<>'STANDARD_TWO_PERSON'
 THEN RAISE EXCEPTION 'J1_STANDARD_PREPARE_REPLAY_FAILED';END IF;
 PERFORM set_config('orotitan.j1.standard_review_id',prepared->>'reviewId',false);
 PERFORM set_config('orotitan.j1.standard_review_sha',prepared->>'reviewSha256',false);
END $standard_prepare$;
RESET ROLE;
DO $locks_closed$
BEGIN
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_standard_review_v1('orotitan:c8:decision:j1-standard-closed',
   current_setting('orotitan.j1.standard_review_id')::uuid,
   current_setting('orotitan.j1.standard_review_sha'),'Different local approver',
   'ACCEPTER J1 SHADOW','GO_ACCEPT_J1_LOCAL_20261201');
  RAISE EXCEPTION 'J1_STANDARD_ACCEPTED_WITH_GLOBAL_LOCK_CLOSED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_ACCEPTANCE_LOCKED' THEN RAISE;END IF;END;
END $locks_closed$;
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET
 enabled=true,activation_authority_ref='GO_ACCEPT_J1_LOCAL_20261201'
WHERE lock_name='GLOBAL_SHADOW';
UPDATE public.orotitan_j0_c8_milestone_activation_v1 SET enabled=true,
 authority_ref='GO_ACCEPT_J1_LOCAL_20261201' WHERE milestone_code='J1';
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET
 activation_authority_ref='GO_ACCEPT_J1_GLOBAL_OTHER_20261201'
WHERE lock_name='GLOBAL_SHADOW';
SET ROLE service_role;
DO $standard_global_authority_divergence$
DECLARE review_id uuid:=current_setting('orotitan.j1.standard_review_id')::uuid;
 review_sha text:=current_setting('orotitan.j1.standard_review_sha');
BEGIN
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_standard_review_v1('orotitan:c8:decision:j1-standard-global-divergence',
   review_id,review_sha,'Different local approver','ACCEPTER J1 SHADOW','GO_ACCEPT_J1_LOCAL_20261201');
  RAISE EXCEPTION 'J1_STANDARD_GLOBAL_AUTHORITY_DIVERGENCE_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_GLOBAL_AUTHORITY_REF_INVALID' THEN RAISE;END IF;END;
END $standard_global_authority_divergence$;
RESET ROLE;
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET
 activation_authority_ref='GO_ACCEPT_J1_OTHER_20261201'
WHERE lock_name='GLOBAL_SHADOW';
SET ROLE service_role;
DO $standard_milestone_authority_divergence$
DECLARE review_id uuid:=current_setting('orotitan.j1.standard_review_id')::uuid;
 review_sha text:=current_setting('orotitan.j1.standard_review_sha');
BEGIN
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_standard_review_v1('orotitan:c8:decision:j1-standard-milestone-divergence',
   review_id,review_sha,'Different local approver','ACCEPTER J1 SHADOW','GO_ACCEPT_J1_OTHER_20261201');
  RAISE EXCEPTION 'J1_STANDARD_MILESTONE_AUTHORITY_DIVERGENCE_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_MILESTONE_AUTHORITY_REF_INVALID' THEN RAISE;END IF;END;
END $standard_milestone_authority_divergence$;
RESET ROLE;
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET
 activation_authority_ref='GO_ACCEPT_J1_LOCAL_20261201'
WHERE lock_name='GLOBAL_SHADOW';
SET ROLE service_role;
DO $standard_negative$
DECLARE review_id uuid:=current_setting('orotitan.j1.standard_review_id')::uuid;
 review_sha text:=current_setting('orotitan.j1.standard_review_sha');
BEGIN
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_standard_review_v1('orotitan:c8:decision:j1-standard-same-person',
   review_id,review_sha,'Independent local reviewer','ACCEPTER J1 SHADOW','GO_ACCEPT_J1_LOCAL_20261201');
  RAISE EXCEPTION 'J1_STANDARD_SAME_PERSON_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_REVIEWER_APPROVER_NOT_DISTINCT' THEN RAISE;END IF;END;
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_standard_review_v1('orotitan:c8:decision:j1-standard-wrong-authority',
   review_id,review_sha,'Different local approver','ACCEPTER J1 SHADOW','GO_ACCEPT_J1_OTHER_20261201');
  RAISE EXCEPTION 'J1_STANDARD_WRONG_AUTHORITY_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_GLOBAL_AUTHORITY_REF_INVALID' THEN RAISE;END IF;END;
END $standard_negative$;
RESET ROLE;
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET solo_j1_owner_enabled=true,
 solo_j1_amendment_ref='https://github.com/robzer13/indice_nexus/blob/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/docs/audits/J1_LOCAL_MATRIX.md',
 solo_j1_amendment_sha256='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e'
WHERE lock_name='GLOBAL_SHADOW';
SET ROLE service_role;
DO $standard_under_solo$
DECLARE review_id uuid:=current_setting('orotitan.j1.standard_review_id')::uuid;
 review_sha text:=current_setting('orotitan.j1.standard_review_sha');
BEGIN
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_standard_review_v1('orotitan:c8:decision:j1-standard-under-solo',
   review_id,review_sha,'Different local approver','ACCEPTER J1 SHADOW','GO_ACCEPT_J1_LOCAL_20261201');
  RAISE EXCEPTION 'J1_STANDARD_ACCEPTED_UNDER_SOLO_MODE';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_GOVERNANCE_MODE_MISMATCH' THEN RAISE;END IF;END;
END $standard_under_solo$;
RESET ROLE;
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET solo_j1_owner_enabled=false,
 solo_j1_amendment_ref=NULL,solo_j1_amendment_sha256=NULL WHERE lock_name='GLOBAL_SHADOW';
SET ROLE service_role;
DO $standard_acceptance$
DECLARE review_id uuid:=current_setting('orotitan.j1.standard_review_id')::uuid;
 review_sha text:=current_setting('orotitan.j1.standard_review_sha');
 decision jsonb;replayed jsonb;
BEGIN
 decision:=public.orotitan_j1_c8_accept_standard_review_v1('orotitan:c8:decision:j1-standard-local',
  review_id,review_sha,'Different local approver','ACCEPTER J1 SHADOW','GO_ACCEPT_J1_LOCAL_20261201');
 replayed:=public.orotitan_j1_c8_accept_standard_review_v1('orotitan:c8:decision:j1-standard-local',
  review_id,review_sha,'Different local approver','ACCEPTER J1 SHADOW','GO_ACCEPT_J1_LOCAL_20261201');
 IF decision->>'status'<>'ACCEPTED' OR replayed->>'status'<>'REPLAYED' OR
  decision->>'accepted'<>'true' OR decision->>'stageStarted'<>'false' OR
  decision->>'published'<>'false' OR replayed->>'decisionId'<>decision->>'decisionId' OR
  (SELECT count(*) FROM public.orotitan_j0_c8_decisions_v1 WHERE milestone_code='J1')<>1 OR
  (SELECT count(*) FROM public.orotitan_j0_c8_decisions_v1 WHERE milestone_code='J0')<>0 OR
  (SELECT count(*) FROM public.orotitan_runs)<>0 OR
  (SELECT count(*) FROM public.orotitan_run_stages)<>0 OR
  (SELECT count(*) FROM public.orotitan_artifacts)<>0 OR
  (SELECT count(*) FROM public.research_snapshots)<>0
 THEN RAISE EXCEPTION 'J1_STANDARD_ACCEPTANCE_OR_NO_CASCADE_FAILED %',decision;END IF;
END $standard_acceptance$;
RESET ROLE;
DO $j0_guard$
BEGIN
 IF (SELECT count(*) FROM public.orotitan_j0_c8_acceptance_control_v1
     WHERE solo_owner_enabled=false AND solo_amendment_ref IS NULL AND solo_amendment_sha256 IS NULL)<>1
 THEN RAISE EXCEPTION 'J0_SOLO_AUTHORITY_CHANGED_BY_J1_STANDARD';END IF;
END $j0_guard$;
SELECT 'J1_STANDARD_TWO_PERSON_LOCAL_MATRIX_PASS' AS result;
