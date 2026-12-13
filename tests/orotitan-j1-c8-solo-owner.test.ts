import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {J1_SOLO_AMENDMENT_SHA256,getSoloOwnerConfig} from '../lib/auth/c8-solo-owner-core';
import {isHostedC8SoloOwnerEnabled,isHostedShadowResearchEnabled} from
 '../lib/orotitan-equity/product/hosted-shadow-research-gate';
import {verifyC8ImmutableGithubMarkdown} from
 '../lib/orotitan-equity/product/c8-immutable-github-markdown';

const owner='11111111-1111-4111-8111-111111111111';
const j1Ref='https://github.com/robzer13/indice_nexus/blob/'+'a'.repeat(40)+
 '/docs/audits/OROTITAN_J1_SOLO_OWNER_GOVERNANCE_AMENDMENT_V1_1.md';
const j1Env={OROTITAN_C8_J1_OWNER_AUTH_ENABLED:'1',
 OROTITAN_C8_J1_AMENDMENT_RATIFIED:'1',
 OROTITAN_C8_OWNER_AUTH_URL:'https://awgsurdyvsyolcgpnygh.supabase.co',
 OROTITAN_EXPECTED_SUPABASE_PROJECT_REF:'awgsurdyvsyolcgpnygh',
 OROTITAN_C8_OWNER_AUTH_PUBLISHABLE_KEY:'sb_publishable_fictional_test_key',
 OROTITAN_C8_SOLO_OWNER_USER_ID:owner,
 OROTITAN_C8_J1_SOLO_AMENDMENT_REF:j1Ref,
 OROTITAN_C8_J1_SOLO_AMENDMENT_SHA256:J1_SOLO_AMENDMENT_SHA256};

test('J1 ratification pin is the exact user-declared V1.1 SHA, separate from J0',()=>{
 assert.equal(J1_SOLO_AMENDMENT_SHA256,'b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e');
 const config=getSoloOwnerConfig(j1Env,'J1');
 assert.equal(config.milestone,'J1');assert.equal(config.ownerUserId,owner);
 assert.equal(config.amendmentRef,j1Ref);assert.equal(config.amendmentSha256,J1_SOLO_AMENDMENT_SHA256);
 assert.throws(()=>getSoloOwnerConfig({...j1Env,OROTITAN_C8_J1_SOLO_AMENDMENT_SHA256:'c'.repeat(64)},'J1'),
  /OWNER_AUTH_CONFIGURATION_DENIED/);
 assert.throws(()=>getSoloOwnerConfig({...j1Env,OROTITAN_C8_J1_AMENDMENT_RATIFIED:'0'},'J1'),
  /OWNER_AUTH_CONFIGURATION_DENIED/);
 assert.throws(()=>getSoloOwnerConfig({...j1Env,OROTITAN_C8_J1_SOLO_AMENDMENT_REF:undefined},'J1'),
  /OWNER_AUTH_CONFIGURATION_DENIED/);
});

test('J1 routes select the server-side milestone and keep prepare separate from accept',()=>{
 const prepare=readFileSync(join(process.cwd(),'app/admin/research-factory/control-tower/c8-gate/prepare/route.ts'),'utf8');
 const accept=readFileSync(join(process.cwd(),'app/admin/research-factory/control-tower/c8-gate/accept/route.ts'),'utf8');
 assert.match(prepare,/requireSoloOwnerAttestation\(process[.]env,v[.]milestone as 'J0'\|'J1'\)/);
 assert.match(prepare,/orotitan_j1_c8_prepare_solo_review_v1/);
 assert.match(prepare,/p_technical_review:technicalReview/);
 assert.match(prepare,/J1_C8_TECHNICAL_REPORT_CONTENT_MISMATCH/);
 assert.match(prepare,/technicalReview[.]implementationAuthor/);
 assert.match(prepare,/technicalReview[.]aiAssistance/);
 assert.match(prepare,/verifyC8ImmutableGithubMarkdown/);
 assert.match(accept,/requireSoloOwnerAttestation\(process[.]env,milestone\)/);
 assert.match(accept,/verifyC8ImmutableGithubMarkdown/);
 assert.match(accept,/orotitan_j1_c8_accept_solo_review_v1/);
 assert.match(accept,/orotitan_j1_c8_accept_standard_review_v1/);
 assert.match(accept,/persistedReadbackVerified:true/);
 for(const source of [prepare,accept]){
  assert.match(source,/requireAdminSession\(\)/);assert.match(source,/ORIGIN_MISMATCH/);
  assert.doesNotMatch(source,/p_owner_user_id:p\./);assert.doesNotMatch(source,/p_amendment_ref:p\./);
 }
});

test('J1 hosted runtime gate remains closed without complete, explicitly enabled SHADOW configuration',()=>{
 assert.equal(isHostedShadowResearchEnabled({}),false);
 assert.equal(isHostedShadowResearchEnabled({
  OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED:'1',OROTITAN_SHARED_INBOX_TEST_ENABLED:'1',
 }),false);
 const fixture={NODE_ENV:'production',VERCEL_ENV:'preview',
  OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED:'1',OROTITAN_SHARED_INBOX_TEST_ENABLED:'1',
  OROTITAN_SHARED_INBOX_TEST_PROJECT_REF:'awgsurdyvsyolcgpnygh',
  OROTITAN_EXPECTED_SUPABASE_PROJECT_REF:'awgsurdyvsyolcgpnygh',
  NEXT_PUBLIC_SUPABASE_URL:'https://awgsurdyvsyolcgpnygh.supabase.co'};
 const allowed={...fixture,OROTITAN_SHARED_INBOX_TEST_URL:'https://awgsurdyvsyolcgpnygh.supabase.co',
  OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY:'synthetic-non-secret-fixture-key-longer-than-forty-characters',
  SUPABASE_SERVICE_ROLE_KEY:'synthetic-non-secret-fixture-key-longer-than-forty-characters',
  ADMIN_PASSWORD:'synthetic-local-only-password',ADMIN_SESSION_SECRET:'synthetic-local-only-session-secret-longer-than-thirty-two-characters'};
 // F09: historical Research is explicitly out of scope on the J1 candidate.
 assert.equal(isHostedShadowResearchEnabled(allowed),false);
 assert.equal(isHostedShadowResearchEnabled({...allowed,OROTITAN_C8_READ_ONLY_ENABLED:'1'}),false);
 assert.equal(isHostedShadowResearchEnabled({...allowed,OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED:'0'}),false);
 const narrow={...allowed,VERCEL_PROJECT_ID:'prj_wyMIRXRlKdiVRdblQl75apBIZgW0',
  OROTITAN_C8_ACCEPTANCE_GO_ENABLED:'0',OROTITAN_C8_SOLO_OWNER_ENABLED:'1',
  OROTITAN_C8_J1_OWNER_AUTH_ENABLED:'1',OROTITAN_C8_J1_AMENDMENT_RATIFIED:'1'};
 delete (narrow as Record<string,string|undefined>).OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED;
 delete (narrow as Record<string,string|undefined>).OROTITAN_SHARED_INBOX_TEST_ENABLED;
 assert.equal(isHostedC8SoloOwnerEnabled(narrow),true);
 assert.equal(isHostedShadowResearchEnabled(narrow),false);
 assert.equal(isHostedC8SoloOwnerEnabled({...narrow,OROTITAN_C8_READ_ONLY_ENABLED:'1'}),false);
});

test('J1 candidate is additive, pins the amendment and keeps both governance modes and locks distinct',()=>{
 const sql=readFileSync(join(process.cwd(),'migrations/20261201_orotitan_j1_c8_solo_owner_attestation_v1_1.sql'),'utf8');
 assert.match(sql,/solo_j1_owner_enabled boolean NOT NULL DEFAULT false/);
 assert.match(sql,new RegExp(J1_SOLO_AMENDMENT_SHA256));
 assert.match(sql,/orotitan_j1_c8_prepare_solo_review_v1/);
 assert.match(sql,/orotitan_j1_c8_prepare_standard_review_v1/);
 assert.match(sql,/technical_review jsonb/);
 assert.match(sql,/J1_C8_SOLO_MIGRATION_REQUIRES_NO_EXISTING_J1_REVIEW/);
 assert.match(sql,/J1_C8_TECHNICAL_REVIEW_BLOCKED/);
 assert.match(sql,/orotitan_j1_c8_accept_solo_review_v1/);
 assert.match(sql,/orotitan_j1_c8_accept_standard_review_v1/);
 assert.match(sql,/activation_authority_ref IS DISTINCT FROM p_authority_ref/);
 assert.match(sql,/J1_C8_GLOBAL_AUTHORITY_REF_INVALID/);
 assert.match(sql,/amendment_sha256 IS NOT NULL/);
 assert.match(sql,/decision_sha256 IS NOT NULL/);
 assert.match(sql,/j0_c8_disabled_without_authority/);
 assert.match(sql,/J1_C8_REVIEW_STALE/);assert.match(sql,/pg_advisory_xact_lock/);
 assert.match(sql,/REVOKE ALL ON FUNCTION/);assert.match(sql,/TO service_role/);
 assert.doesNotMatch(sql,/UPDATE\s+public[.]orotitan_runs/i);
 assert.doesNotMatch(sql,/UPDATE\s+public[.]orotitan_run_stages/i);
 assert.doesNotMatch(sql,/UPDATE\s+public[.]research_snapshots/i);
});

test('fixed Shadow transport only admits gate reads and RPCs; it never consults Supabase locally',()=>{
 const source=readFileSync(join(process.cwd(),'lib/orotitan-equity/product/c8-shadow-service-client.ts'),'utf8');
 assert.match(source,/SHADOW_RESEARCH_ORIGIN/);assert.match(source,/C8_SHADOW_TRANSPORT_DENIED/);
 assert.match(source,/method==='POST'/);
 assert.match(source,/soloOwnerWriteRpcs/);
 assert.match(source,/orotitan_j1_c8_prepare_solo_review_v1/);
 assert.match(source,/orotitan_j1_c8_accept_solo_review_v1/);
 assert.match(source,/redirect:'error'/);
});

test('immutable J1 amendment and technical reports are SHA-verified from one fixed repository',async()=>{
 const bytes=Buffer.from('# local synthetic immutable report\n');
 const sha=createHash('sha256').update(bytes).digest('hex');
 const ref='https://github.com/robzer13/indice_nexus/blob/'+'a'.repeat(40)+
  '/docs/audits/J1_LOCAL_TECHNICAL_REVIEW.md';
 let requested='';
 const fetcher:typeof fetch=async(input,init)=>{
  requested=String(input);
  assert.equal(init?.redirect,'error');
  return new Response(bytes,{status:200,headers:{'content-length':String(bytes.length)}});
 };
 assert.deepEqual(await verifyC8ImmutableGithubMarkdown(ref,sha,fetcher),
  {ok:true,sha256:sha,content:'# local synthetic immutable report\n'});
 assert.equal(requested,'https://raw.githubusercontent.com/robzer13/indice_nexus/'+
  'a'.repeat(40)+'/docs/audits/J1_LOCAL_TECHNICAL_REVIEW.md');
 assert.deepEqual(await verifyC8ImmutableGithubMarkdown(ref,'b'.repeat(64),fetcher),
  {ok:false,error:'C8_IMMUTABLE_SOURCE_HASH_MISMATCH'});
 assert.deepEqual(await verifyC8ImmutableGithubMarkdown(
  'https://example.invalid/report.md',sha,fetcher),
  {ok:false,error:'C8_IMMUTABLE_REFERENCE_INVALID'});
});
