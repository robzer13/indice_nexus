import assert from 'node:assert/strict';
import {once} from 'node:events';
import {createServer} from 'node:http';
import type {AddressInfo} from 'node:net';
import test from 'node:test';
import {NextRequest} from 'next/server';
import {createClient,type SupabaseClient} from '@supabase/supabase-js';
import {createJ2ResearchPreflightGetHandler} from
 '../lib/orotitan-equity/product/runfactory-j2-research-preflight-handler';
import {createJ2ResearchTransportFetch} from
 '../lib/orotitan-equity/product/runfactory-j2-stage-start-shadow-transport';
import {
 isHostedJ2ResearchPreviewEnabled,
 SHADOW_RESEARCH_ORIGIN,
 SHADOW_RESEARCH_PROJECT_REF,
 J2_RESEARCH_PREVIEW_PROJECT_ID,
} from '../lib/orotitan-equity/product/hosted-shadow-research-gate';
import {J2_PILOT_RUN_ID} from
 '../lib/orotitan-equity/product/runfactory-j2-research-admission-v1';
import pack from
 '../contracts/orotitan-equity/v3/contract-pin-pack-v3/OROTITAN_CONTRACT_PIN_PACK_V3_0_2.json';

const issuerId='81736c80-9d6a-4f4e-bbc1-1b418912d94a';
const securityId='e60d26ba-925c-4e02-95b0-6ffd53a73d42';
const dossierId='09815f6c-d1dd-47a0-82f3-f69c0e32860a';
const dataCutoff='2026-10-30';
const syntheticKey='synthetic-local-fixture-key-not-a-credential-000000000000';
const env={
 NODE_ENV:'production',VERCEL_ENV:'preview',
 VERCEL_PROJECT_ID:J2_RESEARCH_PREVIEW_PROJECT_ID,
 OROTITAN_J2_STAGE_START_PROJECT_ID:J2_RESEARCH_PREVIEW_PROJECT_ID,
 OROTITAN_J2_RESEARCH_STAGE_START_ENABLED:'1',
 OROTITAN_SHARED_INBOX_TEST_PROJECT_REF:SHADOW_RESEARCH_PROJECT_REF,
 OROTITAN_EXPECTED_SUPABASE_PROJECT_REF:SHADOW_RESEARCH_PROJECT_REF,
 NEXT_PUBLIC_SUPABASE_URL:SHADOW_RESEARCH_ORIGIN,
 OROTITAN_SHARED_INBOX_TEST_URL:SHADOW_RESEARCH_ORIGIN,
 OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY:syntheticKey,
 SUPABASE_SERVICE_ROLE_KEY:syntheticKey,
 ADMIN_PASSWORD:'synthetic-local-password-only',
 ADMIN_SESSION_SECRET:'synthetic-local-session-secret-0123456789',
} as const;

const run={
 run_id:J2_PILOT_RUN_ID,issuer_id:issuerId,security_id:securityId,
 dossier_id:dossierId,entry_path:'IMPOSED_COMPANY',canonical_mode:'ANALYZE',
 run_type:'INITIAL',run_status:'CREATED',current_stage:null,
 baseline_snapshot_id:null,published_at:null,state_version:2,data_cutoff:dataCutoff,
 process_version:'3.1',pilotage_contract_version:'3.1',
 contract_set_sha256:pack.contract_set_sha256,contract_pins:pack.contract_pins,
};
const verifiedHandoff={
 ok:true,routingStatus:'RUN_READY_FOR_RESEARCH_PREFLIGHT',
 registryReadbackVerified:true,contractReceiptVerified:true,
 researchStageAdmission:false,researchStageStarted:false,
 snapshotCreated:false,published:false,environment:'SHADOW_ONLY',
 productionTouched:false,runId:J2_PILOT_RUN_ID,issuerId,securityId,dossierId,
 dataCutoff,contractSetSha256:pack.contract_set_sha256,
 isin:'FR0000120321',exchange:'XPAR',
};

type FixtureOptions=Readonly<{j1Accepted?:boolean;pgrst303?:boolean}>;
async function localFixture(options:FixtureOptions={}){
 const calls:{method:string;url:string;body:string;contentType:string|null}[]=[];
 const server=createServer(async(req,res)=>{
  let body='';
  for await(const chunk of req)body+=Buffer.from(chunk).toString('utf8');
  const url=new URL(req.url??'/',`http://${req.headers.host}`);
  calls.push({method:req.method??'',url:url.pathname+url.search,body,
   contentType:req.headers['content-type']??null});
  if(url.pathname==='/rest/v1/rpc/orotitan_j0_c8_read_gate_v1'){
   if(options.pgrst303){
    const payload=JSON.stringify({code:'PGRST303',
     message:'JWT issued at future'});
    res.statusCode=401;res.setHeader('content-type','application/json');
    res.setHeader('content-length',Buffer.byteLength(payload));res.end(payload);
    return;
   }
   const milestone=(JSON.parse(body) as {p_milestone:string}).p_milestone;
   const payload=JSON.stringify({milestone,scope:'SHADOW_ONLY',
    humanAcceptanceRequired:true,
    accepted:milestone==='J0'||options.j1Accepted!==false});
   res.statusCode=200;res.setHeader('content-type','application/json');
   res.end(payload);return;
  }
  if(url.pathname==='/rest/v1/orotitan_runs'){
   const payload=JSON.stringify(run);
   res.statusCode=200;
   res.setHeader('content-type',
    req.headers.accept?.includes('vnd.pgrst.object+json')?
     'application/vnd.pgrst.object+json':'application/json');
   res.end(payload);return;
  }
  if(req.method==='GET'&&[
   '/rest/v1/orotitan_run_stages','/rest/v1/research_snapshots',
  ].includes(url.pathname)){
   res.statusCode=200;res.setHeader('content-type','application/json');
   res.end('[]');return;
  }
  res.statusCode=404;res.setHeader('content-type','application/json');
  res.end(JSON.stringify({message:'unexpected fixture request'}));
 });
 server.listen(0,'127.0.0.1');
 await once(server,'listening');
 const address=server.address() as AddressInfo;
 const localOrigin=`http://127.0.0.1:${address.port}`;
 const fixtureFetch:typeof fetch=async(input,init)=>{
  const request=input instanceof Request?input:new Request(input,init);
  const original=new URL(request.url);
  if(original.origin!==SHADOW_RESEARCH_ORIGIN)
   throw Error('fixture adapter received a non-SHADOW target');
  const requestBody=await request.clone().text();
  return fetch(new Request(localOrigin+original.pathname+original.search,{
   method:request.method,headers:request.headers,
   ...(request.method==='GET'||request.method==='HEAD'?{}:{body:requestBody}),
   redirect:'error',signal:request.signal,
  }));
 };
 return {
  calls,fixtureFetch,
  close:()=>new Promise<void>((resolve,reject)=>{
   server.close(error=>error?reject(error):resolve());
   server.closeAllConnections();
  }),
 };
}

function makeClient(fixtureFetch:typeof fetch):SupabaseClient{
 return createClient(SHADOW_RESEARCH_ORIGIN,syntheticKey,{
  auth:{persistSession:false,autoRefreshToken:false,detectSessionInUrl:false},
  global:{fetch:createJ2ResearchTransportFetch(fixtureFetch,env)},
 });
}
function makeHandler(client:SupabaseClient){
 return createJ2ResearchPreflightGetHandler({
  enabled:()=>isHostedJ2ResearchPreviewEnabled(env),
  readVerifiedHandoff:async()=>Response.json(verifiedHandoff),
  getClient:()=>client,
 });
}
function preflightRequest(){
 return new NextRequest('https://j2-preview.example.test/admin/research-factory/j2-research/preflight?runId='+J2_PILOT_RUN_ID);
}

test('J2 preflight route uses Supabase POST RPC transport against local fixtures and stays read-only',async()=>{
 const fixture=await localFixture();
 try{
  const client=makeClient(fixture.fixtureFetch);
  const response=await makeHandler(client)(preflightRequest());
  const body=await response.json() as Record<string,unknown>;
  assert.equal(response.status,200);
  assert.equal(body.ok,true);
  assert.equal(body.readOnly,true);
  assert.equal(body.stageStartAuthorized,false);
  assert.equal(body.rpcExecuted,false);
  assert.deepEqual(fixture.calls.map(call=>call.method).sort(),
   ['GET','GET','GET','POST','POST']);
  const gateCalls=fixture.calls.filter(call=>
   call.url.startsWith('/rest/v1/rpc/orotitan_j0_c8_read_gate_v1'));
  assert.equal(gateCalls.length,2);
  assert.deepEqual(gateCalls.map(call=>call.url),[
   '/rest/v1/rpc/orotitan_j0_c8_read_gate_v1',
   '/rest/v1/rpc/orotitan_j0_c8_read_gate_v1',
  ]);
  assert.deepEqual(gateCalls.map(call=>call.body).sort(),[
   '{"p_milestone":"J0"}','{"p_milestone":"J1"}',
  ]);
  assert.ok(gateCalls.every(call=>call.contentType==='application/json'));
  assert.ok(fixture.calls.every(call=>
   call.method==='GET'||call.url==='/rest/v1/rpc/orotitan_j0_c8_read_gate_v1'));
 }finally{await fixture.close();}
});

test('J2 preflight blocks Research start until J1 acceptance and sends no start RPC',async()=>{
 const fixture=await localFixture({j1Accepted:false});
 try{
  const client=makeClient(fixture.fixtureFetch);
  const response=await makeHandler(client)(preflightRequest());
  const body=await response.json() as Record<string,unknown>;
  assert.equal(response.status,409);
  assert.equal(body.reasonCode,'J2_J1_NOT_ACCEPTED');
  assert.equal(body.stageStartAuthorized,false);
  assert.equal(body.rpcExecuted,false);
  assert.ok(fixture.calls.every(call=>
   !call.url.includes('/rest/v1/rpc/start_orotitan_stage')));
 }finally{await fixture.close();}
});

test('Supabase SDK GET and extra-field gate calls are denied before local transport',async()=>{
 const fixture=await localFixture();
 try{
  const client=makeClient(fixture.fixtureFetch);
  const getResult=await client.rpc('orotitan_j0_c8_read_gate_v1',
   {p_milestone:'J0'},{get:true}).retry(false);
  const extraResult=await client.rpc('orotitan_j0_c8_read_gate_v1',
   {p_milestone:'J0',extra:'forbidden'}).retry(false);
  assert.match(getResult.error?.message??'',/TRANSPORT_DENIED/);
  assert.match(extraResult.error?.message??'',/TRANSPORT_DENIED/);
  assert.equal(fixture.calls.length,0);
 }finally{await fixture.close();}
});

test('Supabase POST RPC with PGRST303 is never retried',async()=>{
 const fixture=await localFixture({pgrst303:true});
 try{
  const client=makeClient(fixture.fixtureFetch);
  const result=await client.rpc('orotitan_j0_c8_read_gate_v1',
   {p_milestone:'J1'});
  assert.ok(result.error);
  assert.equal(fixture.calls.length,1);
  assert.equal(fixture.calls[0].method,'POST');
  assert.equal(fixture.calls[0].body,'{"p_milestone":"J1"}');
 }finally{await fixture.close();}
});
