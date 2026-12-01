-- OROTITAN J1 SOLO_OWNER C8 extension, local additive candidate only.
-- Does not enable a C8 lock, accept a milestone, create a run/stage, or deploy.
BEGIN;

DO $preflight$
BEGIN
 IF EXISTS(SELECT 1 FROM public.orotitan_j0_c8_decisions_v1
           WHERE milestone_code='J1') THEN
  RAISE EXCEPTION 'J1_C8_SOLO_MIGRATION_REQUIRES_NO_EXISTING_J1_DECISION';
 END IF;
 -- Older J1 reviews have no immutable technical-review metadata to satisfy the
 -- new governance constraint. Require a deliberate reconciliation before install.
 IF EXISTS(SELECT 1 FROM public.orotitan_j0_c8_reviews_v1
           WHERE milestone_code='J1') THEN
  RAISE EXCEPTION 'J1_C8_SOLO_MIGRATION_REQUIRES_NO_EXISTING_J1_REVIEW';
 END IF;
END $preflight$;

ALTER TABLE public.orotitan_j0_c8_acceptance_control_v1
 ADD COLUMN IF NOT EXISTS solo_j1_owner_enabled boolean NOT NULL DEFAULT false,
 ADD COLUMN IF NOT EXISTS solo_j1_amendment_ref text,
 ADD COLUMN IF NOT EXISTS solo_j1_amendment_sha256 text;
-- A J1 acceptance binds one exact authority across the global and milestone
-- locks. Preserve J0 tokens while allowing that same J1 authority at both locks.
ALTER TABLE public.orotitan_j0_c8_acceptance_control_v1
 DROP CONSTRAINT IF EXISTS j0_c8_disabled_without_authority;
ALTER TABLE public.orotitan_j0_c8_acceptance_control_v1
 ADD CONSTRAINT j0_c8_disabled_without_authority CHECK(
  (enabled=false AND activation_authority_ref IS NULL) OR
  (enabled=true AND activation_authority_ref IS NOT NULL AND
   activation_authority_ref ~ '^GO_ACCEPT_J[0-8]_[A-Z0-9_]{8,120}$'));
ALTER TABLE public.orotitan_j0_c8_acceptance_control_v1
 DROP CONSTRAINT IF EXISTS j1_c8_solo_ratification_guard;
ALTER TABLE public.orotitan_j0_c8_acceptance_control_v1
 ADD CONSTRAINT j1_c8_solo_ratification_guard CHECK(
  (solo_j1_owner_enabled=false AND solo_j1_amendment_ref IS NULL AND
   solo_j1_amendment_sha256 IS NULL)
  OR (solo_j1_owner_enabled=true AND solo_j1_amendment_ref IS NOT NULL AND
   solo_j1_amendment_sha256 IS NOT NULL AND
   solo_j1_amendment_sha256='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e' AND
   solo_j1_amendment_ref ~
    '^https://github[.]com/robzer13/indice_nexus/blob/[a-f0-9]{40}/docs/audits/[a-zA-Z0-9_.-]+[.]md$'));

ALTER TABLE public.orotitan_j0_c8_reviews_v1
 ADD COLUMN IF NOT EXISTS technical_review jsonb;

CREATE FUNCTION public.orotitan_j1_c8_technical_review_valid_v1(
 p_review jsonb,p_reviewer_label text
) RETURNS boolean LANGUAGE sql IMMUTABLE
SET search_path=pg_catalog AS $$
 SELECT COALESCE(
  jsonb_typeof(p_review)='object' AND
  (SELECT count(*) FROM jsonb_object_keys(p_review))=10
  AND p_review ?& ARRAY['author','implementationAuthor','aiAssistance','method',
   'findings','limitations','blockers','conclusion','reportRef','reportSha256']
  AND jsonb_typeof(p_review->'author')='string'
  AND length(btrim(p_review->>'author')) BETWEEN 4 AND 160
  AND lower(btrim(p_review->>'author'))<>lower(btrim(p_reviewer_label))
  AND jsonb_typeof(p_review->'implementationAuthor')='string'
  AND length(btrim(p_review->>'implementationAuthor')) BETWEEN 4 AND 160
  AND lower(btrim(p_review->>'author'))<>lower(btrim(p_review->>'implementationAuthor'))
  AND jsonb_typeof(p_review->'aiAssistance')='string'
  AND length(btrim(p_review->>'aiAssistance')) BETWEEN 10 AND 500
  AND jsonb_typeof(p_review->'method')='string'
  AND length(btrim(p_review->>'method')) BETWEEN 20 AND 2000
  AND jsonb_typeof(p_review->'findings')='string'
  AND length(btrim(p_review->>'findings')) BETWEEN 20 AND 6000
  AND jsonb_typeof(p_review->'limitations')='string'
  AND length(btrim(p_review->>'limitations')) BETWEEN 10 AND 3000
  AND jsonb_typeof(p_review->'blockers')='string'
  AND length(btrim(p_review->>'blockers')) BETWEEN 3 AND 3000
  AND p_review->>'conclusion' IN ('CONCLUSIVE','INCONCLUSIVE')
  AND p_review->>'reportRef' ~
   '^https://github[.]com/robzer13/indice_nexus/blob/[a-f0-9]{40}/docs/audits/[a-zA-Z0-9_.-]+[.]md$'
  AND p_review->>'reportSha256' ~ '^[a-f0-9]{64}$',false)
$$;
REVOKE ALL ON FUNCTION public.orotitan_j1_c8_technical_review_valid_v1(jsonb,text)
 FROM PUBLIC,anon,authenticated;
GRANT EXECUTE ON FUNCTION public.orotitan_j1_c8_technical_review_valid_v1(jsonb,text)
 TO service_role;

ALTER TABLE public.orotitan_j0_c8_reviews_v1
 DROP CONSTRAINT IF EXISTS j0_c8_review_governance_guard;
ALTER TABLE public.orotitan_j0_c8_reviews_v1
 ADD CONSTRAINT j0_c8_review_governance_guard CHECK(
  (governance_mode='STANDARD_TWO_PERSON' AND auth_provider IS NULL AND
   owner_user_id IS NULL AND amendment_ref IS NULL AND amendment_sha256 IS NULL AND
   ((milestone_code='J1' AND public.orotitan_j1_c8_technical_review_valid_v1(
     technical_review,reviewer_label)) OR
    (milestone_code<>'J1' AND technical_review IS NULL)))
  OR (governance_mode='SOLO_OWNER' AND milestone_code='J0' AND
   auth_provider IS NOT NULL AND auth_provider='SUPABASE_AUTH' AND
   owner_user_id IS NOT NULL AND amendment_ref IS NOT NULL AND amendment_sha256 IS NOT NULL AND
   amendment_ref ~ '^https://github[.]com/robzer13/indice_nexus/blob/[a-f0-9]{40}/docs/audits/[a-zA-Z0-9_.-]+[.]md$' AND
   amendment_sha256 ~ '^[a-f0-9]{64}$' AND technical_review IS NULL)
  OR (governance_mode='SOLO_OWNER' AND milestone_code='J1' AND
   auth_provider IS NOT NULL AND auth_provider='SUPABASE_AUTH' AND
   owner_user_id IS NOT NULL AND amendment_ref IS NOT NULL AND amendment_sha256 IS NOT NULL AND
   amendment_ref ~ '^https://github[.]com/robzer13/indice_nexus/blob/[a-f0-9]{40}/docs/audits/[a-zA-Z0-9_.-]+[.]md$' AND
   amendment_sha256 IS NOT NULL AND
   amendment_sha256='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e' AND
   public.orotitan_j1_c8_technical_review_valid_v1(technical_review,reviewer_label)));

ALTER TABLE public.orotitan_j0_c8_decisions_v1
 DROP CONSTRAINT IF EXISTS j0_c8_decision_governance_guard;
ALTER TABLE public.orotitan_j0_c8_decisions_v1
 ADD CONSTRAINT j0_c8_decision_governance_guard CHECK(
  (governance_mode='STANDARD_TWO_PERSON' AND auth_provider IS NULL AND
   owner_user_id IS NULL AND amendment_ref IS NULL AND amendment_sha256 IS NULL)
  OR (governance_mode='SOLO_OWNER' AND milestone_code='J0' AND
   auth_provider IS NOT NULL AND auth_provider='SUPABASE_AUTH' AND
   owner_user_id IS NOT NULL AND amendment_ref IS NOT NULL AND amendment_sha256 IS NOT NULL AND
   amendment_ref ~ '^https://github[.]com/robzer13/indice_nexus/blob/[a-f0-9]{40}/docs/audits/[a-zA-Z0-9_.-]+[.]md$' AND
   amendment_sha256 ~ '^[a-f0-9]{64}$' AND decision_sha256 IS NOT NULL AND
   decision_sha256 ~ '^[a-f0-9]{64}$')
  OR (governance_mode='SOLO_OWNER' AND milestone_code='J1' AND
   auth_provider IS NOT NULL AND auth_provider='SUPABASE_AUTH' AND
   owner_user_id IS NOT NULL AND amendment_ref IS NOT NULL AND amendment_sha256 IS NOT NULL AND
   amendment_ref ~ '^https://github[.]com/robzer13/indice_nexus/blob/[a-f0-9]{40}/docs/audits/[a-zA-Z0-9_.-]+[.]md$' AND
   amendment_sha256 IS NOT NULL AND
   amendment_sha256='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e' AND
   decision_sha256 IS NOT NULL AND
   decision_sha256 ~ '^[a-f0-9]{64}$'));

-- J1-only owner preparation RPC. The historical J0 overload and its pins stay intact.
CREATE FUNCTION public.orotitan_j1_c8_prepare_solo_review_v1(
 p_review_key text,p_audit_ref text,p_audit_sha256 text,p_reviewer_label text,
 p_evidence_ids uuid[],p_auth_provider text,p_owner_user_id uuid,
 p_amendment_ref text,p_amendment_sha256 text,p_technical_review jsonb
) RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER
SET search_path=pg_catalog,public,extensions AS $$
DECLARE v_old public.orotitan_j0_c8_reviews_v1%ROWTYPE;
 v_review public.orotitan_j0_c8_reviews_v1%ROWTYPE;v_status jsonb;
 v_watermark bigint;v_criteria jsonb;v_csha text;v_hash text;
 v_control public.orotitan_j0_c8_acceptance_control_v1%ROWTYPE;
BEGIN
 IF p_auth_provider IS DISTINCT FROM 'SUPABASE_AUTH' OR p_owner_user_id IS NULL OR
  p_reviewer_label IS DISTINCT FROM ('supabase-auth:'||p_owner_user_id::text) OR
  p_review_key IS NULL OR p_review_key !~ '^orotitan:c8:review:[a-zA-Z0-9:_-]{8,124}$' OR
  p_audit_ref IS NULL OR p_audit_ref !~ '^https://github[.]com/robzer13/indice_nexus/blob/[a-f0-9]{40}/docs/audits/[a-zA-Z0-9_.-]+[.]md$' OR
  p_audit_sha256 IS NULL OR p_audit_sha256 !~ '^[a-f0-9]{64}$' OR
  p_amendment_ref IS NULL OR p_amendment_ref !~ '^https://github[.]com/robzer13/indice_nexus/blob/[a-f0-9]{40}/docs/audits/[a-zA-Z0-9_.-]+[.]md$' OR
  p_amendment_sha256 IS DISTINCT FROM 'b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e' OR
  NOT public.orotitan_j1_c8_technical_review_valid_v1(p_technical_review,p_reviewer_label)
 THEN RAISE EXCEPTION 'J1_C8_SOLO_REVIEW_INPUT_INVALID';END IF;
 SELECT * INTO v_control FROM public.orotitan_j0_c8_acceptance_control_v1
 WHERE lock_name='GLOBAL_SHADOW' FOR SHARE;
 IF NOT FOUND OR v_control.solo_j1_owner_enabled IS DISTINCT FROM true OR
  v_control.solo_j1_amendment_ref IS DISTINCT FROM p_amendment_ref OR
  v_control.solo_j1_amendment_sha256 IS DISTINCT FROM p_amendment_sha256
 THEN RAISE EXCEPTION 'J1_C8_SOLO_AMENDMENT_NOT_RATIFIED';END IF;
 PERFORM pg_catalog.pg_advisory_xact_lock(
  pg_catalog.hashtextextended('orotitan:j0:gate:J1',0));
 SELECT * INTO v_old FROM public.orotitan_j0_c8_reviews_v1 WHERE review_key=p_review_key;
 IF FOUND THEN
  IF v_old.milestone_code IS DISTINCT FROM 'J1' OR
   v_old.audit_ref IS DISTINCT FROM p_audit_ref OR
   v_old.audit_sha256 IS DISTINCT FROM p_audit_sha256 OR
   v_old.reviewer_label IS DISTINCT FROM p_reviewer_label OR
   v_old.evidence_event_ids IS DISTINCT FROM p_evidence_ids OR
   v_old.governance_mode IS DISTINCT FROM 'SOLO_OWNER' OR
   v_old.auth_provider IS DISTINCT FROM p_auth_provider OR
   v_old.owner_user_id IS DISTINCT FROM p_owner_user_id OR
   v_old.amendment_ref IS DISTINCT FROM p_amendment_ref OR
   v_old.amendment_sha256 IS DISTINCT FROM p_amendment_sha256 OR
   v_old.technical_review IS DISTINCT FROM p_technical_review
  THEN RAISE EXCEPTION 'J1_C8_REVIEW_IDEMPOTENCY_CONFLICT';END IF;
  RETURN jsonb_build_object('status','REPLAYED','reviewId',v_old.review_id,
   'reviewSha256',v_old.review_sha256,'accepted',false,'governanceMode','SOLO_OWNER');
 END IF;
 v_status:=public.orotitan_j0_c8_gate_check_v1('J1');
 IF NOT (v_status->>'eligibleForReview')::boolean THEN RAISE EXCEPTION 'J1_C8_GATE_NOT_READY';END IF;
 PERFORM public.orotitan_j0_c8_validate_proofs_v1('J1',p_evidence_ids);
 SELECT gate_criteria INTO v_criteria FROM public.orotitan_j0_milestones_v1
 WHERE milestone_code='J1';
 v_watermark:=(v_status->>'journalWatermark')::bigint;
 v_csha:=encode(extensions.digest(v_criteria::text,'sha256'),'hex');
 v_hash:=encode(extensions.digest(jsonb_build_object(
  'milestone','J1','auditRef',p_audit_ref,'auditSha256',p_audit_sha256,
  'reviewer',p_reviewer_label,'proofIds',to_jsonb(p_evidence_ids),
  'criteriaSha256',v_csha,'journalWatermark',v_watermark,
  'governanceMode','SOLO_OWNER','authProvider',p_auth_provider,
  'ownerUserId',p_owner_user_id,'amendmentRef',p_amendment_ref,
  'amendmentSha256',p_amendment_sha256,'technicalReview',p_technical_review)::text,
  'sha256'),'hex');
 INSERT INTO public.orotitan_j0_c8_reviews_v1(
  review_key,milestone_code,audit_ref,audit_sha256,reviewer_label,
  evidence_event_ids,criteria_sha256,journal_watermark,review_sha256,
  governance_mode,auth_provider,owner_user_id,amendment_ref,amendment_sha256,
  technical_review)
 VALUES(p_review_key,'J1',p_audit_ref,p_audit_sha256,p_reviewer_label,
  p_evidence_ids,v_csha,v_watermark,v_hash,'SOLO_OWNER',p_auth_provider,
  p_owner_user_id,p_amendment_ref,p_amendment_sha256,p_technical_review)
  RETURNING * INTO v_review;
 RETURN jsonb_build_object('status','PREPARED','reviewId',v_review.review_id,
  'reviewSha256',v_review.review_sha256,'journalWatermark',v_watermark,
  'accepted',false,'governanceMode','SOLO_OWNER','stageStarted',false,'published',false);
END $$;
REVOKE ALL ON FUNCTION public.orotitan_j1_c8_prepare_solo_review_v1(
 text,text,text,text,uuid[],text,uuid,text,text,jsonb) FROM PUBLIC,anon,authenticated;
GRANT EXECUTE ON FUNCTION public.orotitan_j1_c8_prepare_solo_review_v1(
 text,text,text,text,uuid[],text,uuid,text,text,jsonb) TO service_role;

-- J1-only owner decision RPC. It requires the global and J1 locks separately.
CREATE FUNCTION public.orotitan_j1_c8_accept_solo_review_v1(
 p_decision_key text,p_review_id uuid,p_review_sha256 text,p_confirmation text,
 p_authority_ref text,p_auth_provider text,p_owner_user_id uuid,
 p_amendment_ref text,p_amendment_sha256 text
) RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER
SET search_path=pg_catalog,public,extensions AS $$
DECLARE v_control public.orotitan_j0_c8_acceptance_control_v1%ROWTYPE;
 v_review public.orotitan_j0_c8_reviews_v1%ROWTYPE;
 v_previous public.orotitan_j0_c8_decisions_v1%ROWTYPE;
 v_decision public.orotitan_j0_c8_decisions_v1%ROWTYPE;v_status jsonb;
 v_criteria jsonb;v_csha text;v_review_hash text;v_decision_hash text;
 v_m_enabled boolean;v_m_authority text;
BEGIN
 IF p_auth_provider IS DISTINCT FROM 'SUPABASE_AUTH' OR p_owner_user_id IS NULL OR
  p_decision_key IS NULL OR p_decision_key !~ '^orotitan:c8:decision:[a-zA-Z0-9:_-]{8,124}$' OR
  p_review_id IS NULL OR p_review_sha256 IS NULL OR p_review_sha256 !~ '^[a-f0-9]{64}$' OR
  p_confirmation IS DISTINCT FROM 'ACCEPTER J1 SHADOW EN MODE SOLO' OR
  p_authority_ref IS NULL OR p_authority_ref !~ '^GO_ACCEPT_J1_SOLO_[A-Z0-9_]{8,115}$' OR
  p_amendment_ref IS NULL OR p_amendment_ref !~ '^https://github[.]com/robzer13/indice_nexus/blob/[a-f0-9]{40}/docs/audits/[a-zA-Z0-9_.-]+[.]md$' OR
  p_amendment_sha256 IS DISTINCT FROM 'b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e'
 THEN RAISE EXCEPTION 'J1_C8_SOLO_DECISION_INPUT_INVALID';END IF;
 SELECT * INTO v_control FROM public.orotitan_j0_c8_acceptance_control_v1
 WHERE lock_name='GLOBAL_SHADOW' FOR UPDATE;
 IF NOT FOUND OR v_control.enabled IS DISTINCT FROM true OR
  v_control.activation_authority_ref IS NULL
 THEN RAISE EXCEPTION 'J1_C8_ACCEPTANCE_LOCKED';END IF;
 IF v_control.activation_authority_ref IS DISTINCT FROM p_authority_ref
 THEN RAISE EXCEPTION 'J1_C8_GLOBAL_AUTHORITY_REF_INVALID';END IF;
 IF v_control.solo_j1_owner_enabled IS DISTINCT FROM true OR
  v_control.solo_j1_amendment_ref IS DISTINCT FROM p_amendment_ref OR
  v_control.solo_j1_amendment_sha256 IS DISTINCT FROM p_amendment_sha256
 THEN RAISE EXCEPTION 'J1_C8_SOLO_AMENDMENT_NOT_RATIFIED';END IF;
 SELECT * INTO v_review FROM public.orotitan_j0_c8_reviews_v1 WHERE review_id=p_review_id;
 IF NOT FOUND OR v_review.review_sha256 IS DISTINCT FROM p_review_sha256
 THEN RAISE EXCEPTION 'J1_C8_REVIEW_NOT_FOUND_OR_HASH_MISMATCH';END IF;
 IF v_review.milestone_code IS DISTINCT FROM 'J1' OR
  v_review.governance_mode IS DISTINCT FROM 'SOLO_OWNER' OR
  v_review.auth_provider IS DISTINCT FROM p_auth_provider OR
  v_review.owner_user_id IS DISTINCT FROM p_owner_user_id OR
  v_review.reviewer_label IS DISTINCT FROM ('supabase-auth:'||p_owner_user_id::text) OR
  v_review.amendment_ref IS DISTINCT FROM p_amendment_ref OR
  v_review.amendment_sha256 IS DISTINCT FROM p_amendment_sha256
 THEN RAISE EXCEPTION 'J1_C8_SOLO_OWNER_ATTESTATION_MISMATCH';END IF;
 IF NOT public.orotitan_j1_c8_technical_review_valid_v1(
  v_review.technical_review,v_review.reviewer_label)
 THEN RAISE EXCEPTION 'J1_C8_TECHNICAL_REVIEW_INVALID';END IF;
 IF v_review.technical_review->>'conclusion'<>'CONCLUSIVE' OR
  upper(btrim(v_review.technical_review->>'blockers'))<>'NONE'
 THEN RAISE EXCEPTION 'J1_C8_TECHNICAL_REVIEW_BLOCKED';END IF;
 SELECT enabled,authority_ref INTO v_m_enabled,v_m_authority
 FROM public.orotitan_j0_c8_milestone_activation_v1
 WHERE milestone_code='J1' FOR UPDATE;
 IF NOT COALESCE(v_m_enabled,false) THEN RAISE EXCEPTION 'J1_C8_MILESTONE_ACCEPTANCE_LOCKED';END IF;
 IF v_m_authority IS DISTINCT FROM p_authority_ref
 THEN RAISE EXCEPTION 'J1_C8_MILESTONE_AUTHORITY_REF_INVALID';END IF;
 PERFORM pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended('orotitan:j0:gate:J1',0));
 SELECT * INTO v_previous FROM public.orotitan_j0_c8_decisions_v1
 WHERE decision_key=p_decision_key;
 IF FOUND THEN
  IF v_previous.milestone_code IS DISTINCT FROM 'J1' OR
   v_previous.review_id IS DISTINCT FROM p_review_id OR
   v_previous.review_sha256 IS DISTINCT FROM p_review_sha256 OR
   v_previous.approver_label IS DISTINCT FROM ('supabase-auth:'||p_owner_user_id::text) OR
   v_previous.consent_phrase IS DISTINCT FROM p_confirmation OR
   v_previous.authority_ref IS DISTINCT FROM p_authority_ref OR
   v_previous.governance_mode IS DISTINCT FROM 'SOLO_OWNER' OR
   v_previous.auth_provider IS DISTINCT FROM p_auth_provider OR
   v_previous.owner_user_id IS DISTINCT FROM p_owner_user_id OR
   v_previous.amendment_ref IS DISTINCT FROM p_amendment_ref OR
   v_previous.amendment_sha256 IS DISTINCT FROM p_amendment_sha256
  THEN RAISE EXCEPTION 'J1_C8_DECISION_IDEMPOTENCY_CONFLICT';END IF;
  RETURN jsonb_build_object('status','REPLAYED','decisionId',v_previous.decision_id,
   'milestone','J1','accepted',true,'governanceMode','SOLO_OWNER',
   'decisionSha256',v_previous.decision_sha256,'stageStarted',false,'published',false);
 END IF;
 v_status:=public.orotitan_j0_c8_gate_check_v1('J1');
 IF NOT (v_status->>'eligibleForReview')::boolean THEN RAISE EXCEPTION 'J1_C8_GATE_NOT_READY';END IF;
 IF (v_status->>'journalWatermark')::bigint IS DISTINCT FROM v_review.journal_watermark
 THEN RAISE EXCEPTION 'J1_C8_REVIEW_STALE';END IF;
 PERFORM public.orotitan_j0_c8_validate_proofs_v1('J1',v_review.evidence_event_ids);
 SELECT gate_criteria INTO v_criteria FROM public.orotitan_j0_milestones_v1
 WHERE milestone_code='J1';
 v_csha:=encode(extensions.digest(v_criteria::text,'sha256'),'hex');
 IF v_csha IS DISTINCT FROM v_review.criteria_sha256
 THEN RAISE EXCEPTION 'J1_C8_CRITERIA_CHANGED';END IF;
 v_review_hash:=encode(extensions.digest(jsonb_build_object(
  'milestone','J1','auditRef',v_review.audit_ref,'auditSha256',v_review.audit_sha256,
  'reviewer',v_review.reviewer_label,'proofIds',to_jsonb(v_review.evidence_event_ids),
  'criteriaSha256',v_review.criteria_sha256,'journalWatermark',v_review.journal_watermark,
  'governanceMode','SOLO_OWNER','authProvider',v_review.auth_provider,
  'ownerUserId',v_review.owner_user_id,'amendmentRef',v_review.amendment_ref,
  'amendmentSha256',v_review.amendment_sha256,
  'technicalReview',v_review.technical_review)::text,'sha256'),'hex');
 IF v_review_hash IS DISTINCT FROM v_review.review_sha256
 THEN RAISE EXCEPTION 'J1_C8_REVIEW_HASH_INTEGRITY_FAILURE';END IF;
 v_decision_hash:=encode(extensions.digest(jsonb_build_object(
  'reviewId',p_review_id,'reviewSha256',p_review_sha256,
  'approver','supabase-auth:'||p_owner_user_id::text,'consent',p_confirmation,
  'authorityRef',p_authority_ref,'governanceMode','SOLO_OWNER',
  'authProvider',p_auth_provider,'ownerUserId',p_owner_user_id,
  'amendmentRef',p_amendment_ref,'amendmentSha256',p_amendment_sha256)::text,
  'sha256'),'hex');
 INSERT INTO public.orotitan_j0_c8_decisions_v1(
  decision_key,milestone_code,review_id,review_sha256,approver_label,
  consent_phrase,authority_ref,governance_mode,auth_provider,owner_user_id,
  amendment_ref,amendment_sha256,decision_sha256)
 VALUES(p_decision_key,'J1',p_review_id,p_review_sha256,
  'supabase-auth:'||p_owner_user_id::text,p_confirmation,p_authority_ref,
  'SOLO_OWNER',p_auth_provider,p_owner_user_id,p_amendment_ref,
  p_amendment_sha256,v_decision_hash) RETURNING * INTO v_decision;
 RETURN jsonb_build_object('status','ACCEPTED','decisionId',v_decision.decision_id,
  'milestone','J1','accepted',true,'governanceMode','SOLO_OWNER',
  'decisionSha256',v_decision.decision_sha256,'stageStarted',false,'published',false);
END $$;
REVOKE ALL ON FUNCTION public.orotitan_j1_c8_accept_solo_review_v1(
 text,uuid,text,text,text,text,uuid,text,text) FROM PUBLIC,anon,authenticated;
GRANT EXECUTE ON FUNCTION public.orotitan_j1_c8_accept_solo_review_v1(
 text,uuid,text,text,text,text,uuid,text,text) TO service_role;

-- Existing STANDARD_TWO_PERSON semantics, scoped to J1's independent authority.
CREATE FUNCTION public.orotitan_j1_c8_prepare_standard_review_v1(
 p_review_key text,p_audit_ref text,p_audit_sha256 text,p_reviewer_label text,
 p_evidence_ids uuid[],p_technical_review jsonb
) RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER
SET search_path=pg_catalog,public,extensions AS $$
DECLARE v_old public.orotitan_j0_c8_reviews_v1%ROWTYPE;
 v_review public.orotitan_j0_c8_reviews_v1%ROWTYPE;v_status jsonb;
 v_watermark bigint;v_criteria jsonb;v_csha text;v_hash text;
BEGIN
 IF p_review_key IS NULL OR p_review_key !~ '^orotitan:c8:review:[a-zA-Z0-9:_-]{8,124}$' OR
  p_audit_ref IS NULL OR p_audit_ref !~ '^https://github[.]com/robzer13/indice_nexus/blob/[a-f0-9]{40}/docs/audits/[a-zA-Z0-9_.-]+[.]md$' OR
  p_audit_sha256 IS NULL OR p_audit_sha256 !~ '^[a-f0-9]{64}$' OR
  p_reviewer_label IS NULL OR length(btrim(p_reviewer_label)) NOT BETWEEN 4 AND 100 OR
  NOT public.orotitan_j1_c8_technical_review_valid_v1(p_technical_review,p_reviewer_label)
 THEN RAISE EXCEPTION 'J1_C8_REVIEW_INPUT_INVALID';END IF;
 PERFORM pg_catalog.pg_advisory_xact_lock(
  pg_catalog.hashtextextended('orotitan:j0:gate:J1',0));
 SELECT * INTO v_old FROM public.orotitan_j0_c8_reviews_v1 WHERE review_key=p_review_key;
 IF FOUND THEN
  IF v_old.milestone_code IS DISTINCT FROM 'J1' OR
   v_old.audit_ref IS DISTINCT FROM p_audit_ref OR
   v_old.audit_sha256 IS DISTINCT FROM p_audit_sha256 OR
   v_old.reviewer_label IS DISTINCT FROM btrim(p_reviewer_label) OR
   v_old.evidence_event_ids IS DISTINCT FROM p_evidence_ids OR
   v_old.governance_mode IS DISTINCT FROM 'STANDARD_TWO_PERSON' OR
   v_old.technical_review IS DISTINCT FROM p_technical_review
  THEN RAISE EXCEPTION 'J1_C8_REVIEW_IDEMPOTENCY_CONFLICT';END IF;
  RETURN jsonb_build_object('status','REPLAYED','reviewId',v_old.review_id,
   'reviewSha256',v_old.review_sha256,'accepted',false,
   'governanceMode','STANDARD_TWO_PERSON');
 END IF;
 v_status:=public.orotitan_j0_c8_gate_check_v1('J1');
 IF NOT (v_status->>'eligibleForReview')::boolean
 THEN RAISE EXCEPTION 'J1_C8_GATE_NOT_READY';END IF;
 PERFORM public.orotitan_j0_c8_validate_proofs_v1('J1',p_evidence_ids);
 SELECT gate_criteria INTO v_criteria FROM public.orotitan_j0_milestones_v1
 WHERE milestone_code='J1';
 v_watermark:=(v_status->>'journalWatermark')::bigint;
 v_csha:=encode(extensions.digest(v_criteria::text,'sha256'),'hex');
 v_hash:=encode(extensions.digest(jsonb_build_object(
  'milestone','J1','auditRef',p_audit_ref,'auditSha256',p_audit_sha256,
  'reviewer',btrim(p_reviewer_label),'proofIds',to_jsonb(p_evidence_ids),
  'criteriaSha256',v_csha,'journalWatermark',v_watermark,
  'technicalReview',p_technical_review)::text,'sha256'),'hex');
 INSERT INTO public.orotitan_j0_c8_reviews_v1(
  review_key,milestone_code,audit_ref,audit_sha256,reviewer_label,
  evidence_event_ids,criteria_sha256,journal_watermark,review_sha256,
  governance_mode,technical_review)
 VALUES(p_review_key,'J1',p_audit_ref,p_audit_sha256,btrim(p_reviewer_label),
  p_evidence_ids,v_csha,v_watermark,v_hash,'STANDARD_TWO_PERSON',p_technical_review)
 RETURNING * INTO v_review;
 RETURN jsonb_build_object('status','PREPARED','reviewId',v_review.review_id,
  'reviewSha256',v_review.review_sha256,'journalWatermark',v_watermark,
  'accepted',false,'governanceMode','STANDARD_TWO_PERSON',
  'stageStarted',false,'published',false);
END $$;
REVOKE ALL ON FUNCTION public.orotitan_j1_c8_prepare_standard_review_v1(
 text,text,text,text,uuid[],jsonb) FROM PUBLIC,anon,authenticated;
GRANT EXECUTE ON FUNCTION public.orotitan_j1_c8_prepare_standard_review_v1(
 text,text,text,text,uuid[],jsonb) TO service_role;

CREATE FUNCTION public.orotitan_j1_c8_accept_standard_review_v1(
 p_decision_key text,p_review_id uuid,p_review_sha256 text,
 p_approver_label text,p_confirmation text,p_authority_ref text
) RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER
SET search_path=pg_catalog,public,extensions AS $$
DECLARE v_control public.orotitan_j0_c8_acceptance_control_v1%ROWTYPE;
 v_review public.orotitan_j0_c8_reviews_v1%ROWTYPE;
 v_previous public.orotitan_j0_c8_decisions_v1%ROWTYPE;
 v_decision public.orotitan_j0_c8_decisions_v1%ROWTYPE;v_status jsonb;
 v_criteria jsonb;v_csha text;v_hash text;v_m_enabled boolean;v_m_authority text;
BEGIN
 IF p_decision_key IS NULL OR p_decision_key !~ '^orotitan:c8:decision:[a-zA-Z0-9:_-]{8,124}$' OR
  p_review_id IS NULL OR p_review_sha256 IS NULL OR p_review_sha256 !~ '^[a-f0-9]{64}$' OR
  p_approver_label IS NULL OR length(btrim(p_approver_label)) NOT BETWEEN 4 AND 100 OR
  p_confirmation IS DISTINCT FROM 'ACCEPTER J1 SHADOW' OR
  p_authority_ref IS NULL OR p_authority_ref !~ '^GO_ACCEPT_J1_[A-Z0-9_]{8,120}$' OR
  p_authority_ref ~ '^GO_ACCEPT_J1_SOLO_'
 THEN RAISE EXCEPTION 'J1_C8_DECISION_INPUT_INVALID';END IF;
 SELECT * INTO v_control FROM public.orotitan_j0_c8_acceptance_control_v1
 WHERE lock_name='GLOBAL_SHADOW' FOR UPDATE;
 IF NOT FOUND OR v_control.enabled IS DISTINCT FROM true OR
  v_control.activation_authority_ref IS NULL
 THEN RAISE EXCEPTION 'J1_C8_ACCEPTANCE_LOCKED';END IF;
 IF v_control.activation_authority_ref IS DISTINCT FROM p_authority_ref
 THEN RAISE EXCEPTION 'J1_C8_GLOBAL_AUTHORITY_REF_INVALID';END IF;
 IF v_control.solo_j1_owner_enabled IS DISTINCT FROM false
 THEN RAISE EXCEPTION 'J1_C8_GOVERNANCE_MODE_MISMATCH';END IF;
 SELECT * INTO v_review FROM public.orotitan_j0_c8_reviews_v1 WHERE review_id=p_review_id;
 IF NOT FOUND OR v_review.review_sha256 IS DISTINCT FROM p_review_sha256
 THEN RAISE EXCEPTION 'J1_C8_REVIEW_NOT_FOUND_OR_HASH_MISMATCH';END IF;
 IF v_review.milestone_code IS DISTINCT FROM 'J1' OR
  v_review.governance_mode IS DISTINCT FROM 'STANDARD_TWO_PERSON'
 THEN RAISE EXCEPTION 'J1_C8_GOVERNANCE_MODE_MISMATCH';END IF;
 IF NOT public.orotitan_j1_c8_technical_review_valid_v1(
  v_review.technical_review,v_review.reviewer_label)
 THEN RAISE EXCEPTION 'J1_C8_TECHNICAL_REVIEW_INVALID';END IF;
 IF v_review.technical_review->>'conclusion'<>'CONCLUSIVE' OR
  upper(btrim(v_review.technical_review->>'blockers'))<>'NONE'
 THEN RAISE EXCEPTION 'J1_C8_TECHNICAL_REVIEW_BLOCKED';END IF;
 IF lower(btrim(v_review.reviewer_label))=lower(btrim(p_approver_label))
 THEN RAISE EXCEPTION 'J1_C8_REVIEWER_APPROVER_NOT_DISTINCT';END IF;
 SELECT enabled,authority_ref INTO v_m_enabled,v_m_authority
 FROM public.orotitan_j0_c8_milestone_activation_v1
 WHERE milestone_code='J1' FOR UPDATE;
 IF NOT COALESCE(v_m_enabled,false)
 THEN RAISE EXCEPTION 'J1_C8_MILESTONE_ACCEPTANCE_LOCKED';END IF;
 IF p_authority_ref IS DISTINCT FROM v_m_authority
 THEN RAISE EXCEPTION 'J1_C8_MILESTONE_AUTHORITY_REF_INVALID';END IF;
 PERFORM pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended('orotitan:j0:gate:J1',0));
 SELECT * INTO v_previous FROM public.orotitan_j0_c8_decisions_v1
 WHERE decision_key=p_decision_key;
 IF FOUND THEN
  IF v_previous.milestone_code IS DISTINCT FROM 'J1' OR
   v_previous.review_id IS DISTINCT FROM p_review_id OR
   v_previous.review_sha256 IS DISTINCT FROM p_review_sha256 OR
   v_previous.approver_label IS DISTINCT FROM btrim(p_approver_label) OR
   v_previous.consent_phrase IS DISTINCT FROM p_confirmation OR
   v_previous.authority_ref IS DISTINCT FROM p_authority_ref OR
   v_previous.governance_mode IS DISTINCT FROM 'STANDARD_TWO_PERSON'
  THEN RAISE EXCEPTION 'J1_C8_DECISION_IDEMPOTENCY_CONFLICT';END IF;
  RETURN jsonb_build_object('status','REPLAYED','decisionId',v_previous.decision_id,
   'milestone','J1','accepted',true,'governanceMode','STANDARD_TWO_PERSON');
 END IF;
 v_status:=public.orotitan_j0_c8_gate_check_v1('J1');
 IF NOT (v_status->>'eligibleForReview')::boolean
 THEN RAISE EXCEPTION 'J1_C8_GATE_NOT_READY';END IF;
 IF (v_status->>'journalWatermark')::bigint IS DISTINCT FROM v_review.journal_watermark
 THEN RAISE EXCEPTION 'J1_C8_REVIEW_STALE';END IF;
 PERFORM public.orotitan_j0_c8_validate_proofs_v1('J1',v_review.evidence_event_ids);
 SELECT gate_criteria INTO v_criteria FROM public.orotitan_j0_milestones_v1
 WHERE milestone_code='J1';
 v_csha:=encode(extensions.digest(v_criteria::text,'sha256'),'hex');
 IF v_csha IS DISTINCT FROM v_review.criteria_sha256
 THEN RAISE EXCEPTION 'J1_C8_CRITERIA_CHANGED';END IF;
 v_hash:=encode(extensions.digest(jsonb_build_object(
  'milestone','J1','auditRef',v_review.audit_ref,'auditSha256',v_review.audit_sha256,
  'reviewer',v_review.reviewer_label,'proofIds',to_jsonb(v_review.evidence_event_ids),
  'criteriaSha256',v_review.criteria_sha256,
  'journalWatermark',v_review.journal_watermark,
  'technicalReview',v_review.technical_review)::text,'sha256'),'hex');
 IF v_hash IS DISTINCT FROM v_review.review_sha256
 THEN RAISE EXCEPTION 'J1_C8_REVIEW_HASH_INTEGRITY_FAILURE';END IF;
 INSERT INTO public.orotitan_j0_c8_decisions_v1(
  decision_key,milestone_code,review_id,review_sha256,approver_label,
  consent_phrase,authority_ref,governance_mode)
 VALUES(p_decision_key,'J1',p_review_id,p_review_sha256,btrim(p_approver_label),
  p_confirmation,p_authority_ref,'STANDARD_TWO_PERSON') RETURNING * INTO v_decision;
 RETURN jsonb_build_object('status','ACCEPTED','decisionId',v_decision.decision_id,
  'milestone','J1','accepted',true,'governanceMode','STANDARD_TWO_PERSON',
  'stageStarted',false,'published',false);
END $$;
REVOKE ALL ON FUNCTION public.orotitan_j1_c8_accept_standard_review_v1(
 text,uuid,text,text,text,text) FROM PUBLIC,anon,authenticated;
GRANT EXECUTE ON FUNCTION public.orotitan_j1_c8_accept_standard_review_v1(
 text,uuid,text,text,text,text) TO service_role;

COMMENT ON FUNCTION public.orotitan_j1_c8_prepare_solo_review_v1(
 text,text,text,text,uuid[],text,uuid,text,text,jsonb) IS
 'J1-only SOLO_OWNER review preparation. Does not accept J1 or start Research.';
COMMENT ON FUNCTION public.orotitan_j1_c8_prepare_standard_review_v1(
 text,text,text,text,uuid[],jsonb) IS
 'J1 STANDARD_TWO_PERSON review preparation with a separately identified pinned technical review.';
COMMENT ON FUNCTION public.orotitan_j1_c8_accept_solo_review_v1(
 text,uuid,text,text,text,text,uuid,text,text) IS
 'J1-only SOLO_OWNER C8 acceptance; independently checks both locks, proofs, watermark and ratified amendment; never starts Research.';
COMMENT ON FUNCTION public.orotitan_j1_c8_accept_standard_review_v1(
 text,uuid,text,text,text,text) IS
 'J1 STANDARD_TWO_PERSON acceptance with a J1-only authority and distinct reviewer/approver.';

COMMIT;
