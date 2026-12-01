\set ON_ERROR_STOP on
SET ROLE service_role;
DO $matrix$
DECLARE i integer;x jsonb;ids uuid[]:='{}'::uuid[];proof uuid;other_id uuid;
 owner_id uuid:='11111111-1111-4111-8111-111111111111';
 other_owner uuid:='22222222-2222-4222-8222-222222222222';
 amendment_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('a',40)||'/docs/audits/J1_LOCAL_MATRIX.md';
 audit_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('b',40)||'/docs/audits/J1_LOCAL_AUDIT.md';
 wrong_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('c',40)||'/docs/audits/J1_OTHER.md';
 amendment_sha text:='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e';
 tech_review jsonb:=jsonb_build_object('author','Synthetic technical reviewer',
  'implementationAuthor','Synthetic local test implementer',
  'aiAssistance','Synthetic local test: AI reviewer disclosure; no human approval.',
  'method','Read only synthetic source and PostgreSQL test review.',
  'findings','Synthetic fixture structure and governance checks were examined.',
  'limitations','Every event and report reference is a local synthetic fixture.',
  'blockers','NONE','conclusion','CONCLUSIVE',
  'reportRef','https://github.com/robzer13/indice_nexus/blob/'||repeat('c',40)||'/docs/audits/J1_LOCAL_TECHNICAL_REVIEW.md',
  'reportSha256',repeat('e',64));
 audit_sha text:=repeat('d',64);prepared jsonb;replay jsonb;review_id uuid;review_hash text;
BEGIN
 IF (SELECT count(*) FROM public.orotitan_j0_c8_acceptance_control_v1
     WHERE lock_name='GLOBAL_SHADOW' AND (enabled OR solo_owner_enabled OR solo_j1_owner_enabled))<>0
 OR (SELECT count(*) FROM public.orotitan_j0_c8_milestone_activation_v1 WHERE enabled)<>0
 THEN RAISE EXCEPTION 'J1_C8_TEST_START_LOCKS_NOT_CLOSED';END IF;
 IF (SELECT count(*) FROM public.orotitan_runs)<>0 OR
    (SELECT count(*) FROM public.orotitan_run_stages)<>0 OR
    (SELECT count(*) FROM public.orotitan_artifacts)<>0 OR
    (SELECT count(*) FROM public.research_snapshots)<>0
 THEN RAISE EXCEPTION 'J1_C8_TEST_FIXTURE_CREATED_RUN_OR_ANALYTICAL_STATE';END IF;
 IF (SELECT count(*) FROM public.orotitan_j0_c8_acceptance_control_v1
     WHERE solo_owner_enabled=false AND solo_amendment_ref IS NULL AND solo_amendment_sha256 IS NULL)<>1
 THEN RAISE EXCEPTION 'J0_RATIFICATION_COLUMNS_NOT_PRESERVED';END IF;
 -- The historical J0 owner RPC must reject every J1-J8 extension attempt.
 FOR i IN 1..8 LOOP
  BEGIN
   PERFORM public.orotitan_j0_c8_prepare_review_v1(
    'orotitan:c8:review:j1-must-not-authorize-j'||i,'J'||i,
    audit_ref,audit_sha,'supabase-auth:'||owner_id,ARRAY[]::uuid[],'SOLO_OWNER',
    'SUPABASE_AUTH',owner_id,amendment_ref,amendment_sha);
   RAISE EXCEPTION 'J0_SOLO_FUNCTION_ACCEPTED_J% ',i;
  EXCEPTION WHEN OTHERS THEN
   IF SQLERRM<>'J0_C8_SOLO_REVIEW_INPUT_INVALID' THEN RAISE;END IF;
  END;
 END LOOP;
 -- Six proofs are insufficient; evidence fixtures are synthetic and local only.
 FOR i IN 1..6 LOOP
  x:=public.orotitan_j0_record_event_v1('orotitan:j0:j1-synthetic-proof-'||i,'J1',
   'EVIDENCE_RECORDED','Local synthetic J1 C'||i,'test:j1-local-c'||i,NULL,
   jsonb_build_object('criterionIndex',i,'source','LOCAL_SYNTHETIC',
    'observations',jsonb_build_array('synthetic observation')));
  IF x->>'status'<>'CREATED' THEN RAISE EXCEPTION 'J1_PROOF_FIXTURE_FAILED';END IF;
 END LOOP;
 BEGIN
  PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-unratified',
   audit_ref,audit_sha,'supabase-auth:'||owner_id,ARRAY[]::uuid[],'SUPABASE_AUTH',
   owner_id,amendment_ref,amendment_sha,tech_review);
  RAISE EXCEPTION 'J1_UNRATIFIED_AMENDMENT_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_SOLO_AMENDMENT_NOT_RATIFIED' THEN RAISE;END IF;END;
 BEGIN
  PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-amendment-absent',
   audit_ref,audit_sha,'supabase-auth:'||owner_id,ARRAY[]::uuid[],'SUPABASE_AUTH',
   owner_id,NULL::text,amendment_sha,tech_review);
  RAISE EXCEPTION 'J1_ABSENT_AMENDMENT_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_SOLO_REVIEW_INPUT_INVALID' THEN RAISE;END IF;END;
END $matrix$;
RESET ROLE;
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET
 solo_j1_owner_enabled=true,
 solo_j1_amendment_ref='https://github.com/robzer13/indice_nexus/blob/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/docs/audits/J1_LOCAL_MATRIX.md',
 solo_j1_amendment_sha256='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e'
WHERE lock_name='GLOBAL_SHADOW';
SET ROLE service_role;
DO $proof_matrix$
DECLARE ids uuid[];proof uuid;owner_id uuid:='11111111-1111-4111-8111-111111111111';
 other_owner uuid:='22222222-2222-4222-8222-222222222222';
 v_amendment_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('a',40)||'/docs/audits/J1_LOCAL_MATRIX.md';
 wrong_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('c',40)||'/docs/audits/J1_OTHER.md';
 audit_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('b',40)||'/docs/audits/J1_LOCAL_AUDIT.md';
 amendment_sha text:='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e';
 audit_sha text:=repeat('d',64);x jsonb;prepared jsonb;replay jsonb;
 tech_review jsonb:=jsonb_build_object('author','Synthetic technical reviewer',
  'implementationAuthor','Synthetic local test implementer',
  'aiAssistance','Synthetic local test: AI reviewer disclosure; no human approval.',
  'method','Read only synthetic source and PostgreSQL test review.',
  'findings','Synthetic fixture structure and governance checks were examined.',
  'limitations','Every event and report reference is a local synthetic fixture.',
  'blockers','NONE','conclusion','CONCLUSIVE',
  'reportRef','https://github.com/robzer13/indice_nexus/blob/'||repeat('c',40)||'/docs/audits/J1_LOCAL_TECHNICAL_REVIEW.md',
  'reportSha256',repeat('e',64));
 blocked_tech_review jsonb;
BEGIN
 x:=public.orotitan_j0_record_event_v1('orotitan:j0:j1-synthetic-proof-7','J1',
  'EVIDENCE_RECORDED','Local synthetic J1 C7 Registry read','test:j1-local-c7',NULL,
  jsonb_build_object('criterionIndex',7,'source','LOCAL_SYNTHETIC',
   'observations',jsonb_build_array('synthetic independent Registry observation')));
 SELECT array_agg(event_id ORDER BY (operator_details->>'criterionIndex')::integer)
 INTO ids FROM public.orotitan_j0_events_v1
 WHERE milestone_code='J1' AND event_type='EVIDENCE_RECORDED'
  AND operator_details->>'source'='LOCAL_SYNTHETIC';
 IF cardinality(ids)<>7 OR
    (public.orotitan_j0_c8_gate_check_v1('J1')->>'eligibleForReview')<>'true'
 THEN RAISE EXCEPTION 'J1_SEVEN_PROOF_GATE_NOT_READY';END IF;
 BEGIN
  PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-missing-proof',
   audit_ref,audit_sha,'supabase-auth:'||owner_id,ids[1:6],'SUPABASE_AUTH',owner_id,
   v_amendment_ref,amendment_sha,tech_review);
  RAISE EXCEPTION 'J1_MISSING_PROOF_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J0_C8_PROOF_VECTOR_INVALID' THEN RAISE;END IF;END;
 -- Wrong owner label, absent/divergent amendment and malformed immutable SHA.
 BEGIN
  PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-wrong-owner',
   audit_ref,audit_sha,'supabase-auth:'||other_owner,ids,'SUPABASE_AUTH',owner_id,v_amendment_ref,amendment_sha,tech_review);
  RAISE EXCEPTION 'J1_WRONG_OWNER_LABEL_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_SOLO_REVIEW_INPUT_INVALID' THEN RAISE;END IF;END;
 BEGIN
  PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-wrong-ref',
   audit_ref,audit_sha,'supabase-auth:'||owner_id,ids,'SUPABASE_AUTH',owner_id,wrong_ref,amendment_sha,tech_review);
  RAISE EXCEPTION 'J1_DIVERGENT_AMENDMENT_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_SOLO_AMENDMENT_NOT_RATIFIED' THEN RAISE;END IF;END;
 BEGIN
  PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-divergent-hash',
   audit_ref,audit_sha,'supabase-auth:'||owner_id,ids,'SUPABASE_AUTH',owner_id,v_amendment_ref,repeat('f',64),tech_review);
  RAISE EXCEPTION 'J1_DIVERGENT_SHA_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_SOLO_REVIEW_INPUT_INVALID' THEN RAISE;END IF;END;
 -- Missing, duplicated, altered and cross-milestone IDs cannot validate against their exact C1-C7 indexes.
 BEGIN
  PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-duplicate-proof',
   audit_ref,audit_sha,'supabase-auth:'||owner_id,
   ARRAY[ids[1],ids[1],ids[3],ids[4],ids[5],ids[6],ids[7]],
   'SUPABASE_AUTH',owner_id,v_amendment_ref,amendment_sha,tech_review);
  RAISE EXCEPTION 'J1_DUPLICATE_PROOF_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J0_C8_PROOF_MISSING_OR_INVALID_C2' THEN RAISE;END IF;END;
 x:=public.orotitan_j0_record_event_v1('orotitan:j0:j0-cross-proof-j1-test','J0',
  'EVIDENCE_RECORDED','Local J0 cross-milestone proof','test:j0-cross-proof',NULL,
  jsonb_build_object('criterionIndex',1,'source','LOCAL_SYNTHETIC'));
 proof:=(x->>'event_id')::uuid;
 BEGIN
  PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-cross-milestone-proof',
   audit_ref,audit_sha,'supabase-auth:'||owner_id,
   ARRAY[proof,ids[2],ids[3],ids[4],ids[5],ids[6],ids[7]],
   'SUPABASE_AUTH',owner_id,v_amendment_ref,amendment_sha,tech_review);
  RAISE EXCEPTION 'J1_CROSS_MILESTONE_PROOF_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J0_C8_PROOF_MISSING_OR_INVALID_C1' THEN RAISE;END IF;END;
 -- The J1-only function takes no caller-controlled milestone and J0 refs remain separate.
 IF (SELECT solo_owner_enabled OR solo_amendment_ref IS NOT NULL OR solo_amendment_sha256 IS NOT NULL
     FROM public.orotitan_j0_c8_acceptance_control_v1 WHERE lock_name='GLOBAL_SHADOW')
 THEN RAISE EXCEPTION 'J1_MUTATED_J0_AUTHORITY';END IF;
 IF (SELECT count(*) FROM pg_proc WHERE oid='public.orotitan_j1_c8_prepare_solo_review_v1(text,text,text,text,uuid[],text,uuid,text,text,jsonb)'::regprocedure
     AND pronargs=10)<>1
 THEN RAISE EXCEPTION 'J1_SOLO_RPC_SIGNATURE_NOT_PINNED';END IF;
 prepared:=public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-solo-local-nominal',
  audit_ref,audit_sha,'supabase-auth:'||owner_id,ids,'SUPABASE_AUTH',owner_id,v_amendment_ref,amendment_sha,tech_review);
 replay:=public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-solo-local-nominal',
  audit_ref,audit_sha,'supabase-auth:'||owner_id,ids,'SUPABASE_AUTH',owner_id,v_amendment_ref,amendment_sha,tech_review);
 IF prepared->>'status'<>'PREPARED' OR prepared->>'accepted'<>'false' OR
    prepared->>'stageStarted'<>'false' OR prepared->>'published'<>'false' OR
    replay->>'status'<>'REPLAYED' OR replay->>'reviewId'<>prepared->>'reviewId'
 THEN RAISE EXCEPTION 'J1_PREPARE_REPLAY_OR_SEPARATION_FAILED %',prepared;END IF;
 BEGIN
  PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-technical-review-self',
   audit_ref,audit_sha,'supabase-auth:'||owner_id,ids,'SUPABASE_AUTH',owner_id,
   v_amendment_ref,amendment_sha,
   tech_review||jsonb_build_object('author','supabase-auth:'||owner_id));
  RAISE EXCEPTION 'J1_TECHNICAL_REVIEW_NOT_INDEPENDENT_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_SOLO_REVIEW_INPUT_INVALID' THEN RAISE;END IF;END;
 blocked_tech_review:=tech_review||jsonb_build_object(
  'blockers','One synthetic unresolved blocker.','conclusion','INCONCLUSIVE',
  'reportRef','https://github.com/robzer13/indice_nexus/blob/'||repeat('d',40)||'/docs/audits/J1_BLOCKED_TECHNICAL_REVIEW.md',
  'reportSha256',repeat('a',64));
 PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-technical-review-blocked',
  audit_ref,audit_sha,'supabase-auth:'||owner_id,ids,'SUPABASE_AUTH',owner_id,
  v_amendment_ref,amendment_sha,blocked_tech_review);
 BEGIN
  PERFORM public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-solo-local-nominal',
   audit_ref,repeat('f',64),'supabase-auth:'||owner_id,ids,'SUPABASE_AUTH',owner_id,v_amendment_ref,amendment_sha,tech_review);
  RAISE EXCEPTION 'J1_REVIEW_IDEMPOTENCY_CONFLICT_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_REVIEW_IDEMPOTENCY_CONFLICT' THEN RAISE;END IF;END;
 IF NOT EXISTS(SELECT 1 FROM public.orotitan_j0_c8_reviews_v1 r
   WHERE r.review_id=(prepared->>'reviewId')::uuid AND r.milestone_code='J1'
    AND r.governance_mode='SOLO_OWNER' AND r.auth_provider='SUPABASE_AUTH'
     AND r.owner_user_id=owner_id AND r.amendment_ref=v_amendment_ref
    AND r.amendment_sha256=amendment_sha AND cardinality(r.evidence_event_ids)=7
    AND r.criteria_sha256 ~ '^[a-f0-9]{64}$' AND r.technical_review=tech_review)
 THEN RAISE EXCEPTION 'J1_REVIEW_BINDINGS_READBACK_FAILED';END IF;
 -- Closed global and milestone locks deny acceptance before any decision write.
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_solo_review_v1('orotitan:c8:decision:j1-global-lock',
   (prepared->>'reviewId')::uuid,prepared->>'reviewSha256','ACCEPTER J1 SHADOW EN MODE SOLO',
   'GO_ACCEPT_J1_SOLO_LOCAL_20261201','SUPABASE_AUTH',owner_id,v_amendment_ref,amendment_sha);
  RAISE EXCEPTION 'J1_GLOBAL_LOCK_BYPASSED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_ACCEPTANCE_LOCKED' THEN RAISE;END IF;END;
END $proof_matrix$;
RESET ROLE;
DO $evidence_immutability$
DECLARE target_event_id uuid;
BEGIN
 SELECT e.event_id INTO STRICT target_event_id FROM public.orotitan_j0_events_v1 e
 WHERE e.milestone_code='J1' AND e.operator_details->>'criterionIndex'='1'
 ORDER BY e.event_seq LIMIT 1;
 BEGIN
  UPDATE public.orotitan_j0_events_v1 SET title='tampered' WHERE public.orotitan_j0_events_v1.event_id=target_event_id;
  RAISE EXCEPTION 'J1_EVIDENCE_ALTERATION_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J0_APPEND_ONLY_HISTORY' THEN RAISE;END IF;END;
END $evidence_immutability$;
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET
 enabled=true,activation_authority_ref='GO_ACCEPT_J1_SOLO_LOCAL_20261201'
WHERE lock_name='GLOBAL_SHADOW';
SET ROLE service_role;
DO $lock_matrix$
DECLARE review_row public.orotitan_j0_c8_reviews_v1%ROWTYPE;
 owner_id uuid:='11111111-1111-4111-8111-111111111111';
 amendment_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('a',40)||'/docs/audits/J1_LOCAL_MATRIX.md';
 amendment_sha text:='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e';
BEGIN
 SELECT * INTO STRICT review_row FROM public.orotitan_j0_c8_reviews_v1
 WHERE review_key='orotitan:c8:review:j1-solo-local-nominal';
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_solo_review_v1('orotitan:c8:decision:j1-milestone-lock',
   review_row.review_id,review_row.review_sha256,'ACCEPTER J1 SHADOW EN MODE SOLO',
   'GO_ACCEPT_J1_SOLO_LOCAL_20261201','SUPABASE_AUTH',owner_id,amendment_ref,amendment_sha);
  RAISE EXCEPTION 'J1_MILESTONE_LOCK_BYPASSED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_MILESTONE_ACCEPTANCE_LOCKED' THEN RAISE;END IF;END;
END $lock_matrix$;
RESET ROLE;
UPDATE public.orotitan_j0_c8_milestone_activation_v1 SET enabled=true,
 authority_ref='GO_ACCEPT_J1_SOLO_LOCAL_20261201' WHERE milestone_code='J1';
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET
 activation_authority_ref='GO_ACCEPT_J1_SOLO_GLOBAL_20261201'
WHERE lock_name='GLOBAL_SHADOW';
SET ROLE service_role;
DO $global_authority_divergence$
DECLARE r public.orotitan_j0_c8_reviews_v1%ROWTYPE;
 owner_id uuid:='11111111-1111-4111-8111-111111111111';
 amendment_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('a',40)||'/docs/audits/J1_LOCAL_MATRIX.md';
 amendment_sha text:='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e';
BEGIN
 SELECT * INTO STRICT r FROM public.orotitan_j0_c8_reviews_v1
 WHERE review_key='orotitan:c8:review:j1-solo-local-nominal';
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_solo_review_v1('orotitan:c8:decision:j1-global-divergence',
   r.review_id,r.review_sha256,'ACCEPTER J1 SHADOW EN MODE SOLO','GO_ACCEPT_J1_SOLO_LOCAL_20261201',
   'SUPABASE_AUTH',owner_id,amendment_ref,amendment_sha);
  RAISE EXCEPTION 'J1_GLOBAL_AUTHORITY_DIVERGENCE_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN
  IF SQLERRM<>'J1_C8_GLOBAL_AUTHORITY_REF_INVALID' THEN RAISE;END IF;
 END;
END $global_authority_divergence$;
RESET ROLE;
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET
 activation_authority_ref='GO_ACCEPT_J1_SOLO_OTHER_20261201'
WHERE lock_name='GLOBAL_SHADOW';
SET ROLE service_role;
DO $milestone_authority_divergence$
DECLARE r public.orotitan_j0_c8_reviews_v1%ROWTYPE;
 owner_id uuid:='11111111-1111-4111-8111-111111111111';
 amendment_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('a',40)||'/docs/audits/J1_LOCAL_MATRIX.md';
 amendment_sha text:='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e';
BEGIN
 SELECT * INTO STRICT r FROM public.orotitan_j0_c8_reviews_v1
 WHERE review_key='orotitan:c8:review:j1-solo-local-nominal';
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_solo_review_v1('orotitan:c8:decision:j1-milestone-divergence',
   r.review_id,r.review_sha256,'ACCEPTER J1 SHADOW EN MODE SOLO','GO_ACCEPT_J1_SOLO_OTHER_20261201',
   'SUPABASE_AUTH',owner_id,amendment_ref,amendment_sha);
  RAISE EXCEPTION 'J1_MILESTONE_AUTHORITY_DIVERGENCE_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN
  IF SQLERRM<>'J1_C8_MILESTONE_AUTHORITY_REF_INVALID' THEN RAISE;END IF;
 END;
END $milestone_authority_divergence$;
RESET ROLE;
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET
 activation_authority_ref='GO_ACCEPT_J1_SOLO_LOCAL_20261201'
WHERE lock_name='GLOBAL_SHADOW';
SET ROLE service_role;
DO $accept_negative$
DECLARE r public.orotitan_j0_c8_reviews_v1%ROWTYPE;
 owner_id uuid:='11111111-1111-4111-8111-111111111111';
 other_owner uuid:='22222222-2222-4222-8222-222222222222';
 amendment_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('a',40)||'/docs/audits/J1_LOCAL_MATRIX.md';
 amendment_sha text:='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e';
BEGIN
 SELECT * INTO STRICT r FROM public.orotitan_j0_c8_reviews_v1
 WHERE review_key='orotitan:c8:review:j1-technical-review-blocked';
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_solo_review_v1('orotitan:c8:decision:j1-technical-review-blocked',
   r.review_id,r.review_sha256,'ACCEPTER J1 SHADOW EN MODE SOLO','GO_ACCEPT_J1_SOLO_LOCAL_20261201',
   'SUPABASE_AUTH',owner_id,amendment_ref,amendment_sha);
  RAISE EXCEPTION 'J1_TECHNICAL_REVIEW_BLOCKED_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_TECHNICAL_REVIEW_BLOCKED' THEN RAISE;END IF;END;
 SELECT * INTO STRICT r FROM public.orotitan_j0_c8_reviews_v1 WHERE review_key='orotitan:c8:review:j1-solo-local-nominal';
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_solo_review_v1('orotitan:c8:decision:j1-wrong-owner',
   r.review_id,r.review_sha256,'ACCEPTER J1 SHADOW EN MODE SOLO','GO_ACCEPT_J1_SOLO_LOCAL_20261201',
   'SUPABASE_AUTH',other_owner,amendment_ref,amendment_sha);
  RAISE EXCEPTION 'J1_OWNER_MISMATCH_BYPASSED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_SOLO_OWNER_ATTESTATION_MISMATCH' THEN RAISE;END IF;END;
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_solo_review_v1('orotitan:c8:decision:j1-wrong-authority',
   r.review_id,r.review_sha256,'ACCEPTER J1 SHADOW EN MODE SOLO','GO_ACCEPT_J1_SOLO_OTHER_20261201',
   'SUPABASE_AUTH',owner_id,amendment_ref,amendment_sha);
  RAISE EXCEPTION 'J1_WRONG_AUTHORITY_BYPASSED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_GLOBAL_AUTHORITY_REF_INVALID' THEN RAISE;END IF;END;
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_solo_review_v1('orotitan:c8:decision:j1-j0-authority',
   r.review_id,r.review_sha256,'ACCEPTER J1 SHADOW EN MODE SOLO','GO_ACCEPT_J0_SOLO_LOCAL_20261201',
   'SUPABASE_AUTH',owner_id,amendment_ref,amendment_sha);
  RAISE EXCEPTION 'J0_AUTHORITY_ACCEPTED_J1';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_SOLO_DECISION_INPUT_INVALID' THEN RAISE;END IF;END;
 -- A standard-mode request cannot consume the active SOLO global authority.
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_standard_review_v1('orotitan:c8:decision:j1-wrong-mode',
   r.review_id,r.review_sha256,'Second reviewer','ACCEPTER J1 SHADOW','GO_ACCEPT_J1_LOCAL_20261201');
  RAISE EXCEPTION 'J1_SOLO_REVIEW_USED_AS_STANDARD';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_GLOBAL_AUTHORITY_REF_INVALID' THEN RAISE;END IF;END;
END $accept_negative$;
RESET ROLE;

-- Fresh J1 evidence after a review invalidates its captured watermark.
SET ROLE service_role;
DO $stale$
DECLARE r public.orotitan_j0_c8_reviews_v1%ROWTYPE;x jsonb;
 owner_id uuid:='11111111-1111-4111-8111-111111111111';
 amendment_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('a',40)||'/docs/audits/J1_LOCAL_MATRIX.md';
 amendment_sha text:='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e';
 ids uuid[];prepared jsonb;
 tech_review jsonb:=jsonb_build_object('author','Synthetic technical reviewer',
  'implementationAuthor','Synthetic local test implementer',
  'aiAssistance','Synthetic local test: AI reviewer disclosure; no human approval.',
  'method','Read only synthetic source and PostgreSQL test review.',
  'findings','Synthetic fixture structure and governance checks were examined.',
  'limitations','Every event and report reference is a local synthetic fixture.',
  'blockers','NONE','conclusion','CONCLUSIVE',
  'reportRef','https://github.com/robzer13/indice_nexus/blob/'||repeat('c',40)||'/docs/audits/J1_LOCAL_TECHNICAL_REVIEW.md',
  'reportSha256',repeat('e',64));
BEGIN
 SELECT * INTO STRICT r FROM public.orotitan_j0_c8_reviews_v1 WHERE review_key='orotitan:c8:review:j1-solo-local-nominal';
 x:=public.orotitan_j0_record_event_v1('orotitan:j0:j1-watermark-after-prepare','J1',
  'EVIDENCE_RECORDED','Local synthetic replay observation after prepare','test:j1-extra-observation',NULL,
  jsonb_build_object('criterionIndex',1,'source','LOCAL_SYNTHETIC'));
 IF x->>'status'<>'CREATED' THEN RAISE EXCEPTION 'J1_WATERMARK_FIXTURE_FAILED';END IF;
 BEGIN
  PERFORM public.orotitan_j1_c8_accept_solo_review_v1('orotitan:c8:decision:j1-stale-watermark',
   r.review_id,r.review_sha256,'ACCEPTER J1 SHADOW EN MODE SOLO','GO_ACCEPT_J1_SOLO_LOCAL_20261201',
   'SUPABASE_AUTH',owner_id,amendment_ref,amendment_sha);
  RAISE EXCEPTION 'J1_STALE_REVIEW_ACCEPTED';
 EXCEPTION WHEN OTHERS THEN IF SQLERRM<>'J1_C8_REVIEW_STALE' THEN RAISE;END IF;END;
 SELECT ARRAY(SELECT DISTINCT ON (operator_details->>'criterionIndex') event_id
  FROM public.orotitan_j0_events_v1 WHERE milestone_code='J1'
   AND event_type='EVIDENCE_RECORDED' AND operator_details->>'source'='LOCAL_SYNTHETIC'
  ORDER BY operator_details->>'criterionIndex',event_seq)
 INTO ids;
 prepared:=public.orotitan_j1_c8_prepare_solo_review_v1('orotitan:c8:review:j1-after-watermark',
  r.audit_ref,r.audit_sha256,'supabase-auth:'||owner_id,ids,'SUPABASE_AUTH',owner_id,
  amendment_ref,amendment_sha,tech_review);
 PERFORM set_config('orotitan.j1.final_review_id',prepared->>'reviewId',false);
 PERFORM set_config('orotitan.j1.final_review_sha',prepared->>'reviewSha256',false);
 IF prepared->>'status'<>'PREPARED' THEN RAISE EXCEPTION 'J1_REPREPARE_AFTER_WATERMARK_FAILED';END IF;
END $stale$;
RESET ROLE;

-- The runner reads these exact identifiers for rollback and concurrent sessions.
SET ROLE service_role;
DO $final_reviews$
DECLARE r public.orotitan_j0_c8_reviews_v1%ROWTYPE;
 owner_id uuid:='11111111-1111-4111-8111-111111111111';
 amendment_ref text:='https://github.com/robzer13/indice_nexus/blob/'||repeat('a',40)||'/docs/audits/J1_LOCAL_MATRIX.md';
 amendment_sha text:='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e';
 ids uuid[];rollback_review jsonb;
 tech_review jsonb:=jsonb_build_object('author','Synthetic technical reviewer',
  'implementationAuthor','Synthetic local test implementer',
  'aiAssistance','Synthetic local test: AI reviewer disclosure; no human approval.',
  'method','Read only synthetic source and PostgreSQL test review.',
  'findings','Synthetic fixture structure and governance checks were examined.',
  'limitations','Every event and report reference is a local synthetic fixture.',
  'blockers','NONE','conclusion','CONCLUSIVE',
  'reportRef','https://github.com/robzer13/indice_nexus/blob/'||repeat('c',40)||'/docs/audits/J1_LOCAL_TECHNICAL_REVIEW.md',
  'reportSha256',repeat('e',64));
BEGIN
 SELECT * INTO STRICT r FROM public.orotitan_j0_c8_reviews_v1
 WHERE review_key='orotitan:c8:review:j1-after-watermark';
 SELECT ARRAY(SELECT DISTINCT ON (operator_details->>'criterionIndex') event_id
  FROM public.orotitan_j0_events_v1 WHERE milestone_code='J1'
   AND event_type='EVIDENCE_RECORDED' AND operator_details->>'source'='LOCAL_SYNTHETIC'
  ORDER BY operator_details->>'criterionIndex',event_seq)
 INTO ids;
 PERFORM set_config('orotitan.j1.rollback_audit_ref',
  'https://github.com/robzer13/indice_nexus/blob/'||repeat('e',40)||'/docs/audits/J1_LOCAL_ROLLBACK_AUDIT.md',false);
 rollback_review:=public.orotitan_j1_c8_prepare_solo_review_v1(
  'orotitan:c8:review:j1-rollback-local',current_setting('orotitan.j1.rollback_audit_ref'),repeat('f',64),
  'supabase-auth:'||owner_id,ids,'SUPABASE_AUTH',owner_id,amendment_ref,amendment_sha,tech_review);
 IF rollback_review->>'status'<>'PREPARED' THEN
  RAISE EXCEPTION 'J1_ROLLBACK_REVIEW_PREPARATION_FAILED';END IF;
 PERFORM set_config('orotitan.j1.rollback_review_id',rollback_review->>'reviewId',false);
 PERFORM set_config('orotitan.j1.rollback_review_sha',rollback_review->>'reviewSha256',false);
END $final_reviews$;
RESET ROLE;
UPDATE public.orotitan_j0_c8_acceptance_control_v1 SET
 enabled=true,activation_authority_ref='GO_ACCEPT_J1_SOLO_LOCAL_20261201'
WHERE lock_name='GLOBAL_SHADOW';
UPDATE public.orotitan_j0_c8_milestone_activation_v1 SET enabled=true,
 authority_ref='GO_ACCEPT_J1_SOLO_LOCAL_20261201' WHERE milestone_code='J1';
SELECT current_setting('orotitan.j1.final_review_id') AS review_id,
       current_setting('orotitan.j1.final_review_sha') AS review_sha256,
       current_setting('orotitan.j1.rollback_review_id') AS rollback_review_id,
       current_setting('orotitan.j1.rollback_review_sha') AS rollback_review_sha256;
