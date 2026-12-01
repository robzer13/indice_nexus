import assert from 'node:assert/strict';
import test from 'node:test';
import {NextRequest} from 'next/server';
import pack from '../contracts/orotitan-equity/v3/contract-pin-pack-v3/OROTITAN_CONTRACT_PIN_PACK_V3_0_2.json';
import {J2_PILOT_RUN_ID} from
 '../lib/orotitan-equity/product/runfactory-j2-research-admission-v1';
import {createJ2ResearchStartPostHandler,type J2StartHandlerDependencies} from
 '../lib/orotitan-equity/product/runfactory-j2-stage-start-handler';

const appOrigin='https://j2-preview.example.test';
const confirmation='GO J2 RESEARCH SHADOW '+J2_PILOT_RUN_ID;
const successfulPreflight={
 ok:true,eligible:true,reasonCode:'J2_RESEARCH_START_PREFLIGHT_PASS',
 stageAdmissionPreflight:'J2_RESEARCH_START_PREFLIGHT_PASS',
 runId:J2_PILOT_RUN_ID,expectedRunStateVersion:2,stage:'RESEARCH',
 stageContractName:pack.contract_pins.research_stage.name,
 stageContractVersion:pack.contract_pins.research_stage.version,
 stageContractSha256:pack.contract_pins.research_stage.content_sha256,
 contractSetSha256:pack.contract_set_sha256,
 stageStartAuthorized:false,rpcExecuted:false,researchExecuted:false,
 publicationAuthorized:false,environment:'SHADOW_ONLY',readOnly:true,
};
const goodBody={
 runId:J2_PILOT_RUN_ID,expectedRunStateVersion:2,
 contractSetSha256:pack.contract_set_sha256,
 stageContractSha256:pack.contract_pins.research_stage.content_sha256,
 confirmation,
};
function request(body:unknown,origin=appOrigin){
 return new NextRequest(appOrigin+'/admin/research-factory/j2-research/start',{
  method:'POST',headers:{origin,'content-type':'application/json'},
  body:JSON.stringify(body),
 });
}
function setup(overrides:Partial<J2StartHandlerDependencies>={}){
 let reads=0,writes=0,auth=0;
 const dependencies:J2StartHandlerDependencies={
  enabled:overrides.enabled??(()=>true),
  requireAdmin:async()=>{auth++;await overrides.requireAdmin?.();},
  preflight:async(request,runId)=>{
   reads++;
   return overrides.preflight?
    overrides.preflight(request,runId):Response.json(successfulPreflight);
  },
  execute:async(plan,verdict)=>{
   writes++;
   return overrides.execute?
    overrides.execute(plan,verdict):{runStateVersion:3,stageStateVersion:1};
  },
 };
 return {handler:createJ2ResearchStartPostHandler(dependencies),
  counts:()=>({reads,writes,auth})};
}

test('J2 authenticated POST returns 200 only after verified stage-start readback',async()=>{
 const x=setup();
 const response=await x.handler(request(goodBody));
 const body=await response.json() as Record<string,unknown>;
 assert.equal(response.status,200);
 assert.equal(body.status,'RESEARCH_STARTED');
 assert.equal(body.runId,J2_PILOT_RUN_ID);
 assert.equal(body.stage,'RESEARCH');
 assert.equal(body.registryReadbackVerified,true);
 assert.equal(body.snapshotCreated,false);
 assert.equal(body.publicationAuthorized,false);
 assert.deepEqual(x.counts(),{auth:1,reads:1,writes:1});
});

test('J2 unauthenticated POST performs no preflight read or Registry write',async()=>{
 const x=setup({requireAdmin:async()=>{throw Error('UNAUTHORIZED');}});
 const response=await x.handler(request(goodBody));
 assert.equal(response.status,401);
 assert.deepEqual(x.counts(),{auth:1,reads:0,writes:0});
});

test('J2 disabled or wrong-environment handler performs no read or write',async()=>{
 const x=setup({enabled:()=>false});
 const response=await x.handler(request(goodBody));
 assert.equal(response.status,404);
 assert.deepEqual(x.counts(),{auth:0,reads:0,writes:0});
});

test('J2 requires accepted J0 and J1 gates before any stage RPC',async()=>{
 for(const reason of ['J2_J0_NOT_ACCEPTED','J2_J1_NOT_ACCEPTED']){
  const x=setup({preflight:async()=>{
   return Response.json({...successfulPreflight,ok:false,eligible:false,
    reasonCode:reason,stageAdmissionPreflight:reason},{status:409});
  }});
  const response=await x.handler(request(goodBody));
  assert.equal(response.status,409);
  assert.deepEqual(x.counts(),{auth:1,reads:1,writes:0});
 }
});

test('J2 refuses an arbitrary run, altered contract, or missing explicit GO',async()=>{
 const arbitrary=setup();
 const badRun=await arbitrary.handler(request({...goodBody,
  runId:'db00ce77-04eb-492b-a76b-164ecbe9ccfe'}));
 assert.equal(badRun.status,409);
 assert.deepEqual(arbitrary.counts(),{auth:1,reads:0,writes:0});

 const badContract=setup();
 const badPin=await badContract.handler(request({...goodBody,
  contractSetSha256:'0'.repeat(64)}));
 assert.equal(badPin.status,409);
 assert.deepEqual(badContract.counts(),{auth:1,reads:1,writes:0});

 const noGo=setup();
 const missingGo=await noGo.handler(request({...goodBody,confirmation:'YES'}));
 assert.equal(missingGo.status,403);
 assert.deepEqual(noGo.counts(),{auth:1,reads:1,writes:0});
});

test('J2 reports uncertain RPC failures and never retries the write',async()=>{
 const x=setup({execute:async()=>{throw Error('CAS_OR_TRANSPORT_FAILURE');}});
 const response=await x.handler(request(goodBody));
 const body=await response.json() as Record<string,unknown>;
 assert.equal(response.status,503);
 assert.equal(body.checkPersistedRunBeforeAnyRetry,true);
 assert.deepEqual(x.counts(),{auth:1,reads:1,writes:1});
});

test('J2 rejects cross-origin POSTs before Registry access',async()=>{
 const x=setup();
 const response=await x.handler(request(goodBody,'https://attacker.example'));
 assert.equal(response.status,403);
 assert.deepEqual(x.counts(),{auth:1,reads:0,writes:0});
});
