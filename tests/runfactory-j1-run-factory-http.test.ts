import assert from 'node:assert/strict';
import {once} from 'node:events';
import {createServer} from 'node:http';
import type {AddressInfo} from 'node:net';
import test from 'node:test';
import {register} from 'node:module';
import {NextRequest} from 'next/server';
import {createClient,type SupabaseClient} from '@supabase/supabase-js';
import pack from '../contracts/orotitan-equity/v3/contract-pin-pack-v3/OROTITAN_CONTRACT_PIN_PACK_V3_0_2.json';
import {buildP0EShadowInitialPlan} from
 '../lib/orotitan-equity/product/runfactory-p0e-shadow-plan-v1';
import {createJ1RunFactoryTransportFetch} from
 '../lib/orotitan-equity/product/runfactory-j1-shadow-transport';
import {
 SHADOW_RESEARCH_ORIGIN,SHADOW_RESEARCH_PROJECT_REF,
 J1_IDENTITY_PREVIEW_PROJECT_ID,type HostedShadowEnv,
} from '../lib/orotitan-equity/product/hosted-shadow-research-gate';

// Test-only adapter for Next.js's server-only marker, matching the C8 harness.
// Real route, policy, SDK and transport are loaded, not mocked.
register('./module-mock-hooks.mjs',import.meta.url,{
 data:{
  resolutions:[['server-only','mock:server-only']],
  sources:[['mock:server-only','export {};']],
  modulePrefixes:[new URL('../app/',import.meta.url).href,new URL('../lib/',import.meta.url).href],
 },
});
const routeModule=import('../app/admin/research-factory/run-preflight/commit/route');

const appOrigin='https://j1-preview.example.test';
const issuerId='81736c80-9d6a-4f4e-bbc1-1b418912d94a';
const securityId='e60d26ba-925c-4e02-95b0-6ffd53a73d42';
const dossierId='09815f6c-d1dd-47a0-82f3-f69c0e32860a';
const firstRunId='c25cf3ac-89d4-491e-9f8d-ef30a9cc767a';
const dataCutoff='2026-10-30';
const isin='FR0000121972';
const exchange='XPAR';
const syntheticKey='synthetic-local-fixture-key-not-a-credential-000000000000';
const j1Env:HostedShadowEnv={
 NODE_ENV:'production',VERCEL_ENV:'preview',
 VERCEL_PROJECT_ID:J1_IDENTITY_PREVIEW_PROJECT_ID,
 OROTITAN_C8_READ_ONLY_ENABLED:'1',
 OROTITAN_C8_ACCEPTANCE_GO_ENABLED:'0',
 OROTITAN_J1_RUN_FACTORY_ENABLED:'1',
 OROTITAN_SHARED_INBOX_TEST_PROJECT_REF:SHADOW_RESEARCH_PROJECT_REF,
 OROTITAN_EXPECTED_SUPABASE_PROJECT_REF:SHADOW_RESEARCH_PROJECT_REF,
 NEXT_PUBLIC_SUPABASE_URL:SHADOW_RESEARCH_ORIGIN,
 OROTITAN_SHARED_INBOX_TEST_URL:SHADOW_RESEARCH_ORIGIN,
 OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY:syntheticKey,
 SUPABASE_SERVICE_ROLE_KEY:syntheticKey,
 ADMIN_PASSWORD:'synthetic-local-password-only',
 ADMIN_SESSION_SECRET:'synthetic-local-session-secret-0123456789',
};
const plan=buildP0EShadowInitialPlan({
 issuerId,securityId,dossierId,isin,exchange,dataCutoff,currentSnapshotId:null,
});
const proof={
 profileId:'OROTITAN_V3_1' as const,
 contractSetSha256:pack.contract_set_sha256,
 pinCount:15,passedPinCount:15,canonicalBytes:1500,
 checks:[],allOriginalBytesVerified:true as const,registryMutated:false as const,
};

type Scenario=Readonly<{j0Accepted?:boolean;existingRunId?:string|null;
 failCreateTransport?:boolean}>;
type TransportCall=Readonly<{method:string;url:string;body:string;
 contentType:string|null}>;

async function localShadowFixture(scenario:Scenario={}){
 const persistedRunId=scenario.existingRunId??null;
 let currentRunId=persistedRunId;
 let newRunCount=0;
 const calls:TransportCall[]=[];
 const runRow=()=>({
  run_id:currentRunId,issuer_id:issuerId,security_id:securityId,
  dossier_id:dossierId,entry_path:'IMPOSED_COMPANY',canonical_mode:'ANALYZE',
  run_type:'INITIAL',run_status:'CREATED',current_stage:null,state_version:2,
  data_cutoff:dataCutoff,contract_set_sha256:pack.contract_set_sha256,
  contract_pins:pack.contract_pins,process_version:'3.1',
  pilotage_contract_version:'3.1',baseline_snapshot_id:null,published_at:null,
 });
 const server=createServer(async(req,res)=>{
  let raw='';
  for await(const chunk of req)raw+=Buffer.from(chunk).toString('utf8');
  const url=new URL(req.url??'/',`http://${req.headers.host}`);
  const accept=String(req.headers.accept??'');
  const send=(status:number,value:unknown)=>{
   const body=JSON.stringify(value);
   res.statusCode=status;res.setHeader('content-type','application/json');
   res.setHeader('content-length',Buffer.byteLength(body));res.end(body);
  };
  if(req.method==='POST'&&url.pathname===
    '/rest/v1/rpc/orotitan_j0_c8_read_gate_v1'){
   const body=JSON.parse(raw) as {p_milestone:string};
   send(200,{milestone:body.p_milestone,
    accepted:scenario.j0Accepted!==false});return;
  }
  if(req.method==='POST'&&url.pathname===
    '/rest/v1/rpc/orotitan_shadow_create_initial_run_v3_1'){
   const args=JSON.parse(raw) as Record<string,unknown>;
   if(currentRunId===null){currentRunId=firstRunId;newRunCount++;}
   send(200,{
    run_id:currentRunId,status:persistedRunId?'REPLAYED':'CREATED',
    issuer_id:issuerId,security_id:securityId,dossier_id:dossierId,
    contract_set_sha256:args.p_contract_set_sha256,
    atomic_creation_and_binding:true,run_stage_started:false,
    snapshot_created:false,publication_authorized:false,
   });return;
  }
  if(req.method!=='GET'){
   send(405,{message:'fixture only permits reads and the two scoped RPCs'});return;
  }
  if(url.pathname==='/rest/v1/issuers'){
   send(200,{issuer_id:issuerId,display_name:"L'Oréal"});return;
  }
  if(url.pathname==='/rest/v1/securities'){
   send(200,{security_id:securityId,issuer_id:issuerId,isin,exchange,
    primary_listing:true});return;
  }
  if(url.pathname==='/rest/v1/research_dossiers'){
   send(200,{dossier_id:dossierId,issuer_id:issuerId,active:true,
    current_snapshot_id:null});return;
  }
  if(url.pathname==='/rest/v1/orotitan_runs'){
   if(accept.includes('vnd.pgrst.object+json')){send(200,runRow());return;}
   send(200,persistedRunId?[{
    run_id:persistedRunId,creation_idempotency_key:plan.creationIdempotencyKey,
    contract_set_sha256:pack.contract_set_sha256,run_status:'CREATED',
   }]:[]);return;
  }
  if(url.pathname==='/rest/v1/orotitan_p0e_run_admission_receipts_v1'){
   send(200,{run_id:currentRunId,
    creation_idempotency_key:plan.creationIdempotencyKey,
    profile_id:'OROTITAN_V3_1',contract_set_sha256:pack.contract_set_sha256,
    publication_authorized:false});return;
  }
  if(url.pathname==='/rest/v1/orotitan_run_events'){
   send(200,[{event_type:'RUN_CREATED'},{event_type:'RUN_IDENTITY_BOUND'}]);return;
  }
  if(url.pathname==='/rest/v1/orotitan_run_stages'||
     url.pathname==='/rest/v1/research_snapshots'){
   send(200,[]);return;
  }
  send(404,{message:'unexpected fixture request',path:url.pathname});
 });
 server.listen(0,'127.0.0.1');
 await once(server,'listening');
 const address=server.address() as AddressInfo;
 const fixtureOrigin=`http://127.0.0.1:${address.port}`;
 const fixtureFetch:typeof fetch=async(input,init)=>{
  const request=input instanceof Request?input:new Request(input,init);
  const original=new URL(request.url);
  if(original.origin!==SHADOW_RESEARCH_ORIGIN)
   throw Error('fixture adapter received a non-SHADOW target');
  const body=await request.clone().text();
  calls.push({method:request.method,url:original.pathname+original.search,
   body,contentType:request.headers.get('content-type')});
  if(scenario.failCreateTransport&&request.method==='POST'&&
     original.pathname==='/rest/v1/rpc/orotitan_shadow_create_initial_run_v3_1')
   throw Error('synthetic local RPC transport failure');
  return fetch(new Request(fixtureOrigin+original.pathname+original.search,{
   method:request.method,headers:request.headers,
   ...(request.method==='GET'||request.method==='HEAD'?{}:{body}),
   redirect:'error',signal:request.signal,
  }));
 };
 return {
  calls,fixtureFetch,newRunCount:()=>newRunCount,
  close:()=>new Promise<void>((resolve,reject)=>{
   server.close(error=>error?reject(error):resolve());server.closeAllConnections();
  }),
 };
}

function clientFor(fixtureFetch:typeof fetch):SupabaseClient{
 return createClient(SHADOW_RESEARCH_ORIGIN,syntheticKey,{
  auth:{persistSession:false,autoRefreshToken:false,detectSessionInUrl:false},
  global:{fetch:createJ1RunFactoryTransportFetch(fixtureFetch,j1Env)},
 });
}

function commitRequest(expectedExistingRunId:string|null){
 return new NextRequest(appOrigin+'/admin/research-factory/run-preflight/commit',{
  method:'POST',headers:{origin:appOrigin,'content-type':'application/json'},
  body:JSON.stringify({
   profileId:'OROTITAN_V3_1',intent:'INITIAL_RUN_SHADOW_ONLY',
   issuerId,securityId,dossierId,isin,exchange,dataCutoff,
   expectedExistingRunId,
   confirmation:'GO P0-E SHADOW '+isin+' '+dataCutoff,
  }),
 });
}

function handlerFor(client:SupabaseClient,j1Enabled=true){
 return async (request:NextRequest)=>{
  const {createRunPreflightCommitPostHandler}=await routeModule;
  return createRunPreflightCommitPostHandler({
   j1Enabled:()=>j1Enabled,
   requireAdmin:async()=>{},getJ1Client:()=>client,
   verifyPins:async()=>proof,
  })(request);
 };
}

test('J1 synthetic INITIAL creation uses real Supabase SDK, J0 POST and independent Registry readback',async()=>{
 const fixture=await localShadowFixture();
 try{
  const response=await handlerFor(clientFor(fixture.fixtureFetch))(
   commitRequest(null));
  const body=await response.json() as Record<string,unknown>;
  assert.equal(response.status,200);
  assert.equal(body.status,'CREATED');
  assert.equal(body.runId,firstRunId);
  assert.equal(body.all15OriginalContractBytesVerified,true);
  assert.equal(body.persistedReadbackVerified,true);
  assert.equal(body.stageStarted,false);
  assert.equal(body.snapshotCreated,false);
  assert.equal(body.published,false);
  assert.equal(fixture.newRunCount(),1);
  const gate=fixture.calls.find(call=>call.url===
   '/rest/v1/rpc/orotitan_j0_c8_read_gate_v1');
  assert.ok(gate);
  assert.equal(gate.method,'POST');
  assert.equal(gate.body,'{"p_milestone":"J0"}');
  assert.equal(gate.contentType,'application/json');
  const rpcCalls=fixture.calls.filter(call=>call.method==='POST');
  assert.deepEqual(rpcCalls.map(call=>call.url),[
   '/rest/v1/rpc/orotitan_j0_c8_read_gate_v1',
   '/rest/v1/rpc/orotitan_shadow_create_initial_run_v3_1',
  ]);
  assert.ok(fixture.calls.some(call=>call.method==='GET'&&
   call.url.startsWith('/rest/v1/orotitan_runs?')));
  assert.ok(fixture.calls.some(call=>call.method==='GET'&&
   call.url.startsWith('/rest/v1/orotitan_p0e_run_admission_receipts_v1?')));
  assert.ok(fixture.calls.some(call=>call.method==='GET'&&
   call.url.startsWith('/rest/v1/orotitan_run_events?')));
  assert.ok(fixture.calls.some(call=>call.method==='GET'&&
   call.url.startsWith('/rest/v1/orotitan_run_stages?')));
  assert.ok(fixture.calls.some(call=>call.method==='GET'&&
   call.url.startsWith('/rest/v1/research_snapshots?')));
  assert.ok(fixture.calls.every(call=>
   !call.url.includes('/storage/')&&!call.url.includes('artifact')));
 }finally{await fixture.close();}
});

test('J1 synthetic replay preserves the existing Run and creates no second Run',async()=>{
 const fixture=await localShadowFixture({existingRunId:firstRunId});
 try{
  const response=await handlerFor(clientFor(fixture.fixtureFetch))(
   commitRequest(firstRunId));
  const body=await response.json() as Record<string,unknown>;
  assert.equal(response.status,200);
  assert.equal(body.status,'REPLAYED');
  assert.equal(body.runId,firstRunId);
  assert.equal(fixture.newRunCount(),0);
  assert.equal(fixture.calls.filter(call=>call.method==='POST'&&
   call.url==='/rest/v1/rpc/orotitan_shadow_create_initial_run_v3_1').length,1);
  assert.ok(fixture.calls.every(call=>
   call.method==='GET'||call.url==='/rest/v1/rpc/orotitan_j0_c8_read_gate_v1'||
   call.url==='/rest/v1/rpc/orotitan_shadow_create_initial_run_v3_1'));
 }finally{await fixture.close();}
});

test('J1 refuses creation unless the synthetic J0 fixture reports accepted',async()=>{
 const fixture=await localShadowFixture({j0Accepted:false});
 try{
  const response=await handlerFor(clientFor(fixture.fixtureFetch))(
   commitRequest(null));
  const body=await response.json() as Record<string,unknown>;
  assert.equal(response.status,409);
  assert.equal(body.error,'J1_J0_ACCEPTANCE_REQUIRED');
  assert.equal(fixture.calls.length,1);
  assert.equal(fixture.calls[0].method,'POST');
  assert.equal(fixture.newRunCount(),0);
 }finally{await fixture.close();}
});

test('J1 transport denies GET gate, non-J0/extra bodies, alternate RPCs and origins',async()=>{
 const fixture=await localShadowFixture();
 try{
  const client=clientFor(fixture.fixtureFetch);
  const legacyGet=await client.rpc('orotitan_j0_c8_read_gate_v1',
   {p_milestone:'J0'},{get:true}).retry(false);
  const wrongMilestone=await client.rpc('orotitan_j0_c8_read_gate_v1',
   {p_milestone:'J1'}).retry(false);
  const extraField=await client.rpc('orotitan_j0_c8_read_gate_v1',
   {p_milestone:'J0',extra:'forbidden'}).retry(false);
  const transport=createJ1RunFactoryTransportFetch(fixture.fixtureFetch,j1Env);
  const outOfScope=await Promise.all([
   transport(new Request(SHADOW_RESEARCH_ORIGIN+
    '/rest/v1/rpc/start_orotitan_stage',{method:'POST',
     headers:{'content-type':'application/json'},body:'{}'})),
   transport(new Request(SHADOW_RESEARCH_ORIGIN+
    '/rest/v1/rpc/orotitan_j0_c8_read_gate_v1?x=y',{method:'POST',
     headers:{'content-type':'application/json'},body:'{"p_milestone":"J0"}'})),
   transport(new Request('https://other-project.supabase.co/rest/v1/issuers')),
  ].map(p=>p.then(()=>false,()=>true)));
  assert.match(legacyGet.error?.message??'',/TRANSPORT_DENIED/);
  assert.match(wrongMilestone.error?.message??'',/TRANSPORT_DENIED/);
  assert.match(extraField.error?.message??'',/TRANSPORT_DENIED/);
  assert.deepEqual(outOfScope,[true,true,true]);
  assert.equal(fixture.calls.length,0);
 }finally{await fixture.close();}
});

test('J1 admission POST is attempted once after a transport failure',async()=>{
 const fixture=await localShadowFixture({failCreateTransport:true});
 try{
  const response=await handlerFor(clientFor(fixture.fixtureFetch))(
   commitRequest(null));
  const body=await response.json() as Record<string,unknown>;
  assert.equal(response.status,503);
  assert.equal(body.registryMayHaveBeenMutated,true);
  assert.equal(fixture.calls.filter(call=>call.url===
   '/rest/v1/rpc/orotitan_shadow_create_initial_run_v3_1').length,1);
  assert.equal(fixture.calls.filter(call=>call.url===
   '/rest/v1/rpc/orotitan_j0_c8_read_gate_v1').length,1);
  assert.equal(fixture.newRunCount(),0);
 }finally{await fixture.close();}
});

test('F09 J1 transport denies invalid project and conflicting profiles before fixture fetch',async()=>{
 const fixture=await localShadowFixture();
 try{
  for(const patch of [{VERCEL_PROJECT_ID:undefined},{VERCEL_PROJECT_ID:'other'},{OROTITAN_C8_SOLO_OWNER_ENABLED:'1'},{OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED:'1'},{ADMIN_SESSION_SECRET:' '.repeat(40)}]){
   const transport=createJ1RunFactoryTransportFetch(fixture.fixtureFetch,{...j1Env,...patch});
   await assert.rejects(transport(new Request(SHADOW_RESEARCH_ORIGIN+'/rest/v1/rpc/orotitan_shadow_create_initial_run_v3_1',{method:'POST',body:'{}'})),/J1_SHADOW_TRANSPORT_DENIED/);
  }
  assert.equal(fixture.calls.length,0);
 }finally{await fixture.close();}
});
