import assert from 'node:assert/strict';
import test from 'node:test';
import {classifyExecutionProfile} from '../lib/orotitan-equity/product/shadow-execution-policy';
import {isHostedC8SoloOwnerEnabled,isHostedC8ReadOnlyEnabled,isHostedShadowResearchEnabled} from '../lib/orotitan-equity/product/hosted-shadow-research-gate';
const origin='https://awgsurdyvsyolcgpnygh.supabase.co';
const ref='awgsurdyvsyolcgpnygh';
const env:Record<string,string|undefined>={NODE_ENV:'production',VERCEL_ENV:'preview',VERCEL_PROJECT_ID:'prj_wyMIRXRlKdiVRdblQl75apBIZgW0',NEXT_PUBLIC_SUPABASE_URL:origin,OROTITAN_SHARED_INBOX_TEST_URL:origin,OROTITAN_EXPECTED_SUPABASE_PROJECT_REF:ref,OROTITAN_SHARED_INBOX_TEST_PROJECT_REF:ref,SUPABASE_SERVICE_ROLE_KEY:'fixture'.repeat(8),OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY:'fixture'.repeat(8),ADMIN_PASSWORD:'fixture'.repeat(4),ADMIN_SESSION_SECRET:'fixture'.repeat(8),OROTITAN_C8_ACCEPTANCE_GO_ENABLED:'0',OROTITAN_C8_SOLO_OWNER_ENABLED:'1',OROTITAN_C8_J1_OWNER_AUTH_ENABLED:'1',OROTITAN_C8_J1_AMENDMENT_RATIFIED:'1',};
const cases:Array<[string,Record<string,string|undefined>,boolean]>=[
 ['VALID_PROFILE',{},true],
 ['MISSING_PROJECT',{VERCEL_PROJECT_ID:undefined},false],
 ['WRONG_PROJECT',{VERCEL_PROJECT_ID:'other'},false],
 ['J2_PROJECT',{VERCEL_PROJECT_ID:'prj_RBi6Sw0XcL0AbxSHVfoTwDkyQAHE'},false],
 ['WRONG_BACKEND',{NEXT_PUBLIC_SUPABASE_URL:'https://other.supabase.co'},false],
 ['KEY_MISMATCH',{SUPABASE_SERVICE_ROLE_KEY:'different'.repeat(8)},false],
 ['BLANK_SESSION_SECRET',{ADMIN_SESSION_SECRET:' '.repeat(40)},false],
 ['J2_FLAG',{OROTITAN_J2_RESEARCH_STAGE_START_ENABLED:'1'},false],
 ['RESEARCH_FLAG_ZERO',{OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED:'0'},false],
 ['MIXED_RESEARCH',{OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED:'1',OROTITAN_SHARED_INBOX_TEST_ENABLED:'1'},false],
 ['INVALID_ACCEPTANCE',{OROTITAN_C8_ACCEPTANCE_GO_ENABLED:'invalid'},false],
 ['MISSING_ACCEPTANCE',{OROTITAN_C8_ACCEPTANCE_GO_ENABLED:undefined},false],
 ['MIXED_PROFILE',{OROTITAN_J1_RUN_FACTORY_ENABLED:'1'},false],
 ['B_ACCEPTANCE_CONFIG',{OROTITAN_C8_ACCEPTANCE_GO_ENABLED:'1'},true],
];
for(const [name,patch,expected] of cases)test('F09 B gate '+name,()=>{
 const fixture={...env,...patch};
 assert.equal(classifyExecutionProfile(fixture),expected?'B_SHADOW':'DENIED');
 assert.equal(isHostedC8SoloOwnerEnabled(fixture),expected);
 assert.equal(isHostedC8ReadOnlyEnabled(fixture),false);
 assert.equal(isHostedShadowResearchEnabled(fixture),false);
});
