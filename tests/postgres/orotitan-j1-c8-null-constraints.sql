\set ON_ERROR_STOP on
-- Exercise the physical CHECK constraints directly as the local fixture owner.
-- RPC validation is intentionally not involved in these NULL rejection checks.
DO $control_null_constraints$
DECLARE v_constraint text;
 j1_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('a',40)||'/docs/audits/J1_LOCAL_MATRIX.md';
BEGIN
 BEGIN
  UPDATE public.orotitan_j0_c8_acceptance_control_v1
  SET enabled=true,activation_authority_ref=NULL WHERE lock_name='GLOBAL_SHADOW';
  RAISE EXCEPTION 'GLOBAL_AUTHORITY_NULL_ACCEPTED';
 EXCEPTION WHEN check_violation THEN
  GET STACKED DIAGNOSTICS v_constraint=CONSTRAINT_NAME;
  IF v_constraint IS DISTINCT FROM 'j0_c8_disabled_without_authority' THEN RAISE;END IF;
 END;
 BEGIN
  UPDATE public.orotitan_j0_c8_acceptance_control_v1
  SET solo_owner_enabled=true,solo_amendment_ref=j1_ref,solo_amendment_sha256=NULL
  WHERE lock_name='GLOBAL_SHADOW';
  RAISE EXCEPTION 'J0_AMENDMENT_SHA_NULL_ACCEPTED';
 EXCEPTION WHEN check_violation THEN
  GET STACKED DIAGNOSTICS v_constraint=CONSTRAINT_NAME;
  IF v_constraint IS DISTINCT FROM 'j0_c8_solo_ratification_guard' THEN RAISE;END IF;
 END;
 BEGIN
  UPDATE public.orotitan_j0_c8_acceptance_control_v1
  SET solo_j1_owner_enabled=true,solo_j1_amendment_ref=j1_ref,
   solo_j1_amendment_sha256=NULL WHERE lock_name='GLOBAL_SHADOW';
  RAISE EXCEPTION 'J1_AMENDMENT_SHA_NULL_ACCEPTED';
 EXCEPTION WHEN check_violation THEN
  GET STACKED DIAGNOSTICS v_constraint=CONSTRAINT_NAME;
  IF v_constraint IS DISTINCT FROM 'j1_c8_solo_ratification_guard' THEN RAISE;END IF;
 END;
END $control_null_constraints$;

DO $governance_null_constraints$
DECLARE v_milestone text;v_field text;v_constraint text;v_rejected boolean;
 v_owner uuid:='11111111-1111-4111-8111-111111111111';
 v_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('a',40)||'/docs/audits/J1_LOCAL_MATRIX.md';
 v_tech jsonb:=jsonb_build_object(
  'author','Synthetic technical reviewer',
  'implementationAuthor','Synthetic local test implementer',
  'aiAssistance','Synthetic local fixture; no human approval.',
  'method','Direct database constraint validation with synthetic rows.',
  'findings','The SQL constraint rejects each absent required authority field.',
  'limitations','Every identifier and report reference is a local synthetic fixture.',
  'blockers','NONE','conclusion','CONCLUSIVE',
  'reportRef','https://github.com/robzer13/indice_nexus/blob/'||repeat('c',40)||'/docs/audits/J1_LOCAL_TECHNICAL_REVIEW.md',
  'reportSha256',repeat('e',64));
 v_review_id_j0 uuid;v_review_id_j1 uuid;
BEGIN
 FOREACH v_milestone IN ARRAY ARRAY['J0','J1'] LOOP
  FOREACH v_field IN ARRAY CASE WHEN v_milestone='J1'
   THEN ARRAY['auth_provider','owner_user_id','amendment_ref','amendment_sha256','technical_review']
   ELSE ARRAY['auth_provider','owner_user_id','amendment_ref','amendment_sha256'] END LOOP
   v_rejected:=false;v_constraint:=NULL;
   BEGIN
    INSERT INTO public.orotitan_j0_c8_reviews_v1(
     review_key,milestone_code,audit_ref,audit_sha256,reviewer_label,
     evidence_event_ids,criteria_sha256,journal_watermark,review_sha256,
     governance_mode,auth_provider,owner_user_id,amendment_ref,amendment_sha256,
     technical_review)
    VALUES(
     'orotitan:c8:review:physical-null-'||lower(v_milestone)||'-'||v_field,
     v_milestone,v_ref,repeat('d',64),'supabase-auth:'||v_owner,
     ARRAY[gen_random_uuid(),gen_random_uuid(),gen_random_uuid(),gen_random_uuid(),
       gen_random_uuid(),gen_random_uuid(),gen_random_uuid()],
     repeat('e',64),1,repeat('f',64),'SOLO_OWNER',
     CASE WHEN v_field='auth_provider' THEN NULL::text ELSE 'SUPABASE_AUTH' END,
     CASE WHEN v_field='owner_user_id' THEN NULL::uuid ELSE v_owner END,
     CASE WHEN v_field='amendment_ref' THEN NULL::text ELSE v_ref END,
     CASE WHEN v_field='amendment_sha256' THEN NULL::text
       ELSE 'b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e' END,
     CASE WHEN v_field='technical_review' THEN NULL::jsonb ELSE v_tech END);
   EXCEPTION WHEN check_violation THEN
    v_rejected:=true;
    GET STACKED DIAGNOSTICS v_constraint=CONSTRAINT_NAME;
   END;
   IF NOT v_rejected OR v_constraint IS DISTINCT FROM 'j0_c8_review_governance_guard' THEN
    RAISE EXCEPTION 'PHYSICAL_REVIEW_NULL_CONSTRAINT_FAILED milestone=% field=% constraint=%',
     v_milestone,v_field,v_constraint;
   END IF;
  END LOOP;
 END LOOP;

 INSERT INTO public.orotitan_j0_c8_reviews_v1(
  review_key,milestone_code,audit_ref,audit_sha256,reviewer_label,
  evidence_event_ids,criteria_sha256,journal_watermark,review_sha256,
  governance_mode,auth_provider,owner_user_id,amendment_ref,amendment_sha256,
  technical_review)
 VALUES('orotitan:c8:review:physical-parent-j0','J0',v_ref,repeat('d',64),
  'Physical fixture reviewer',ARRAY[gen_random_uuid(),gen_random_uuid(),gen_random_uuid(),
   gen_random_uuid(),gen_random_uuid(),gen_random_uuid(),gen_random_uuid()],
  repeat('e',64),1,repeat('a',64),'STANDARD_TWO_PERSON',NULL,NULL,NULL,NULL,NULL)
 RETURNING review_id INTO v_review_id_j0;
 INSERT INTO public.orotitan_j0_c8_reviews_v1(
  review_key,milestone_code,audit_ref,audit_sha256,reviewer_label,
  evidence_event_ids,criteria_sha256,journal_watermark,review_sha256,
  governance_mode,auth_provider,owner_user_id,amendment_ref,amendment_sha256,
  technical_review)
 VALUES('orotitan:c8:review:physical-parent-j1','J1',v_ref,repeat('d',64),
  'Physical fixture reviewer',ARRAY[gen_random_uuid(),gen_random_uuid(),gen_random_uuid(),
   gen_random_uuid(),gen_random_uuid(),gen_random_uuid(),gen_random_uuid()],
  repeat('e',64),1,repeat('b',64),'STANDARD_TWO_PERSON',NULL,NULL,NULL,NULL,v_tech)
 RETURNING review_id INTO v_review_id_j1;

 FOREACH v_milestone IN ARRAY ARRAY['J0','J1'] LOOP
  FOREACH v_field IN ARRAY ARRAY['auth_provider','owner_user_id','amendment_ref',
    'amendment_sha256','decision_sha256'] LOOP
   v_rejected:=false;v_constraint:=NULL;
   BEGIN
    INSERT INTO public.orotitan_j0_c8_decisions_v1(
     decision_key,milestone_code,review_id,review_sha256,approver_label,
     consent_phrase,authority_ref,governance_mode,auth_provider,owner_user_id,
     amendment_ref,amendment_sha256,decision_sha256)
    VALUES(
     'orotitan:c8:decision:physical-null-'||lower(v_milestone)||'-'||v_field,
     v_milestone,CASE WHEN v_milestone='J0' THEN v_review_id_j0 ELSE v_review_id_j1 END,
     CASE WHEN v_milestone='J0' THEN repeat('a',64) ELSE repeat('b',64) END,
     'Physical fixture approver','ACCEPTER '||v_milestone||' SHADOW EN MODE SOLO',
     'GO_ACCEPT_'||v_milestone||'_SOLO_PHYSICAL_TEST','SOLO_OWNER',
     CASE WHEN v_field='auth_provider' THEN NULL::text ELSE 'SUPABASE_AUTH' END,
     CASE WHEN v_field='owner_user_id' THEN NULL::uuid ELSE v_owner END,
     CASE WHEN v_field='amendment_ref' THEN NULL::text ELSE v_ref END,
     CASE WHEN v_field='amendment_sha256' THEN NULL::text
       ELSE 'b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e' END,
     CASE WHEN v_field='decision_sha256' THEN NULL::text ELSE repeat('c',64) END);
   EXCEPTION WHEN check_violation THEN
    v_rejected:=true;
    GET STACKED DIAGNOSTICS v_constraint=CONSTRAINT_NAME;
   END;
   IF NOT v_rejected OR v_constraint IS DISTINCT FROM 'j0_c8_decision_governance_guard' THEN
    RAISE EXCEPTION 'PHYSICAL_DECISION_NULL_CONSTRAINT_FAILED milestone=% field=% constraint=%',
     v_milestone,v_field,v_constraint;
   END IF;
  END LOOP;
 END LOOP;
END $governance_null_constraints$;

SELECT 'J1_C8_PHYSICAL_J0_J1_NULL_CONSTRAINTS_PASS' AS result;
