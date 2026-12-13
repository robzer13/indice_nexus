import assert from 'node:assert/strict';
import { createHmac, createHash } from 'node:crypto';
import { register } from 'node:module';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import type { NextRequest } from 'next/server';

const ownerId='11111111-1111-4111-8111-111111111111';
const amendmentSha='b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e';
const projectOrigin='https://awgsurdyvsyolcgpnygh.supabase.co';
const amendmentRef='https://github.com/robzer13/indice_nexus/blob/'+'a'.repeat(40)+
 '/docs/audits/OROTITAN_J1_SOLO_OWNER_GOVERNANCE_AMENDMENT_V1_1.md';
const auditRef='https://github.com/robzer13/indice_nexus/blob/'+'b'.repeat(40)+
 '/docs/audits/J1_HTTP_AUDIT.md';
const reportRef='https://github.com/robzer13/indice_nexus/blob/'+'c'.repeat(40)+
 '/docs/audits/J1_HTTP_TECHNICAL_REVIEW.md';
const auditBytes=Buffer.from('Synthetic local J1 audit review content.\n');
const reportFields={
 author:'Synthetic technical reviewer',
 implementationAuthor:'Synthetic HTTP fixture implementer',
 aiAssistance:'Synthetic HTTP fixture; no human review is claimed.',
 method:'Local HTTP route and PostgREST contract testing.',
 findings:'The route prepares, reads back, and accepts a local synthetic review.',
 limitations:'All identities and Registry rows are local HTTP fixtures.',
 blockers:'NONE',
 conclusion:'CONCLUSIVE',
};
const reportBytes=Buffer.from(Object.values(reportFields).join('\n')+'\n');
const reportSha=createHash('sha256').update(reportBytes).digest('hex');
const amendmentBytes=readFileSync(join(process.cwd(),
 'docs/audits/OROTITAN_J1_SOLO_OWNER_GOVERNANCE_AMENDMENT_V1_1.md'));
assert.equal(createHash('sha256').update(amendmentBytes).digest('hex'),amendmentSha);
const technicalReview={...reportFields,reportRef,reportSha256:reportSha};
const reviewId='33333333-3333-4333-8333-333333333333';
const reviewSha='f'.repeat(64);
const decisionId='44444444-4444-4444-8444-444444444444';
const decisionSha='e'.repeat(64);
const j1Authority='GO_ACCEPT_J1_SOLO_LOCAL_20261201';
const localOwnerToken='synthetic-local-owner-token';
const localOtp='123456';
const sessionSecret='synthetic-local-session-secret-longer-than-thirty-two-characters';
const serviceKey='synthetic-local-service-key-with-no-remote-authority-over-forty-chars';
const upstreamCalls:Array<{kind:string;method:string;path:string;body:string}> = [];

const mockSources=new Map<string,string>([
 ['mock:server-only','export {};'],
 ['mock:next-headers',`
  export async function cookies(){
   const jar=globalThis.__c8HttpCookies??{};
   return {get(name){const value=jar[name];return value===undefined?undefined:{value};}};
  }
 `],
]);
register('./module-mock-hooks.mjs',import.meta.url,{
 data:{
  resolutions:[['server-only','mock:server-only'],['next/headers','mock:next-headers']],
  sources:[...mockSources],
  modulePrefixes:[new URL('../app/',import.meta.url).href,new URL('../lib/',import.meta.url).href],
 },
});

type LocalReview=Record<string,unknown>;
type LocalDecision=Record<string,unknown>;
const state:{
 control:{enabled:boolean;activation_authority_ref:string|null;solo_j1_owner_enabled:boolean;
  solo_j1_amendment_ref:string;solo_j1_amendment_sha256:string};
 milestone:{enabled:boolean;authority_ref:string|null};
 review:LocalReview|null;
 decision:LocalDecision|null;
 otpEmail:string|null;
}={
 control:{enabled:false,activation_authority_ref:null,solo_j1_owner_enabled:true,
  solo_j1_amendment_ref:amendmentRef,solo_j1_amendment_sha256:amendmentSha},
 milestone:{enabled:false,authority_ref:null},review:null,decision:null,otpEmail:null,
};

function sendJson(res:ServerResponse,status:number,value:unknown,headers:Record<string,string>={}){
 const bytes=Buffer.from(JSON.stringify(value));
 res.writeHead(status,{'content-type':'application/json','content-length':String(bytes.length),...headers});
 res.end(bytes);
}
async function requestBody(req:IncomingMessage):Promise<string>{
 const chunks:Buffer[]=[];
 for await(const chunk of req)chunks.push(Buffer.isBuffer(chunk)?chunk:Buffer.from(chunk));
 return Buffer.concat(chunks).toString('utf8');
}
function readCookieHeader(value:string|undefined):Record<string,string>{
 const result:Record<string,string>={};
 for(const pair of (value??'').split(';')){
  const [name,...parts]=pair.trim().split('=');
  if(name&&parts.length)result[name]=parts.join('=');
 }
 return result;
}
function sendText(res:ServerResponse,bytes:Buffer){
 res.writeHead(200,{'content-type':'text/markdown; charset=utf-8','content-length':String(bytes.length)});
 res.end(bytes);
}

const upstreamServer=createServer(async(req,res)=>{
 const body=await requestBody(req);
 const kind=String(req.headers['x-c8-test-kind']??'');
 const url=new URL(req.url??'/',`http://${req.headers.host??'127.0.0.1'}`);
 upstreamCalls.push({kind,method:req.method??'GET',path:url.pathname+url.search,body});
 if(kind==='github'){
  if(url.pathname.endsWith('/OROTITAN_J1_SOLO_OWNER_GOVERNANCE_AMENDMENT_V1_1.md'))
   return sendText(res,amendmentBytes);
  if(url.pathname.endsWith('/J1_HTTP_TECHNICAL_REVIEW.md'))return sendText(res,reportBytes);
  if(url.pathname.endsWith('/J1_HTTP_AUDIT.md'))return sendText(res,auditBytes);
  return sendJson(res,404,{message:'local fixture not found'});
 }
 if(kind!=='supabase')return sendJson(res,403,{message:'unrecognized local fixture host'});
 if(url.pathname==='/auth/v1/otp'){
  const args=JSON.parse(body||'{}') as {email?:unknown;create_user?:unknown};
  if(req.method!=='POST'||args.email!=='owner@local.invalid'||args.create_user!==false)
   return sendJson(res,400,{message:'invalid local OTP request'});
  state.otpEmail=args.email;
  return sendJson(res,200,{message_id:'local-otp-message-id'});
 }
 if(url.pathname==='/auth/v1/verify'){
  const args=JSON.parse(body||'{}') as {email?:unknown;token?:unknown;type?:unknown};
  if(req.method!=='POST'||args.email!==state.otpEmail||args.token!==localOtp||args.type!=='email')
   return sendJson(res,401,{message:'invalid local OTP'});
  const expiresAt=Math.floor(Date.now()/1000)+3600;
  return sendJson(res,200,{access_token:localOwnerToken,token_type:'bearer',expires_in:3600,
   expires_at:expiresAt,refresh_token:'synthetic-local-refresh-token',user:{
    id:ownerId,email:'owner@local.invalid',email_confirmed_at:'2026-12-01T00:00:00Z',
    is_anonymous:false,aud:'authenticated',role:'authenticated',app_metadata:{provider:'email'},
    user_metadata:{},identities:[],created_at:'2026-12-01T00:00:00Z',
   }});
 }
 if(url.pathname==='/auth/v1/user'){
  if(req.headers.authorization!==`Bearer ${localOwnerToken}`)
   return sendJson(res,401,{message:'invalid local owner bearer token'});
  return sendJson(res,200,{id:ownerId,email:'owner@local.invalid',
   email_confirmed_at:'2026-12-01T00:00:00Z',is_anonymous:false,
   app_metadata:{provider:'email'},user_metadata:{}});
 }
 if(url.pathname==='/rest/v1/rpc/orotitan_j0_c8_read_gate_v1'){
  const args=JSON.parse(body||'{}') as {p_milestone?:string};
  return sendJson(res,200,{milestone:args.p_milestone,preparedReviews:state.review?1:0,
   accepted:Boolean(state.decision),acceptanceEnabled:state.control.enabled&&state.milestone.enabled,
   acceptanceAllowedNow:false,eligibleForReview:true,journalWatermark:7,
   alreadyAccepted:Boolean(state.decision)});
 }
 if(url.pathname==='/rest/v1/rpc/orotitan_j1_c8_prepare_solo_review_v1'){
  const args=JSON.parse(body) as Record<string,unknown>;
  state.review={review_id:reviewId,review_key:args.p_review_key,milestone_code:'J1',
   audit_ref:args.p_audit_ref,audit_sha256:args.p_audit_sha256,
   reviewer_label:args.p_reviewer_label,evidence_event_ids:args.p_evidence_ids,
   review_sha256:reviewSha,journal_watermark:7,governance_mode:'SOLO_OWNER',
   auth_provider:args.p_auth_provider,owner_user_id:args.p_owner_user_id,
   amendment_ref:args.p_amendment_ref,amendment_sha256:args.p_amendment_sha256,
   technical_review:args.p_technical_review};
  return sendJson(res,200,{status:'PREPARED',reviewId,reviewSha256:reviewSha,
   accepted:false,stageStarted:false,published:false});
 }
 if(url.pathname==='/rest/v1/rpc/orotitan_j1_c8_accept_solo_review_v1'){
  const args=JSON.parse(body) as Record<string,unknown>;
  if(args.p_authority_ref!==state.control.activation_authority_ref||
     args.p_authority_ref!==state.milestone.authority_ref)
   return sendJson(res,409,{message:'J1_C8_AUTHORITY_REF_INVALID'});
  state.decision={decision_id:decisionId,decision_key:args.p_decision_key,milestone_code:'J1',
   review_id:args.p_review_id,review_sha256:args.p_review_sha256,
   approver_label:`supabase-auth:${ownerId}`,consent_phrase:args.p_confirmation,
   authority_ref:args.p_authority_ref,decision_status:'ACCEPTED',scope:'SHADOW_ONLY',
   governance_mode:'SOLO_OWNER',auth_provider:args.p_auth_provider,
   owner_user_id:args.p_owner_user_id,amendment_ref:args.p_amendment_ref,
   amendment_sha256:args.p_amendment_sha256,decision_sha256:decisionSha};
  return sendJson(res,200,{status:'ACCEPTED',decisionId,decisionSha256:decisionSha,
   accepted:true,stageStarted:false,published:false});
 }
 if(url.pathname.startsWith('/rest/v1/orotitan_j0_c8_acceptance_control_v1')){
  return sendJson(res,200,url.searchParams.has('select')?state.control:state.control,
   {'content-range':'0-0/1'});
 }
 if(url.pathname.startsWith('/rest/v1/orotitan_j0_c8_milestone_activation_v1'))
  return sendJson(res,200,state.milestone,{'content-range':'0-0/1'});
 if(url.pathname.startsWith('/rest/v1/orotitan_j0_c8_reviews_v1')){
  if(req.method==='HEAD'){
   res.writeHead(200,{'content-range':`*/${state.review?1:0}`});return res.end();
  }
  if(url.searchParams.has('review_id'))return sendJson(res,200,state.review??{},
   {'content-range':'0-0/1'});
  return sendJson(res,200,state.review?[state.review]:[],
   {'content-range':`*/${state.review?1:0}`});
 }
 if(url.pathname.startsWith('/rest/v1/orotitan_j0_c8_decisions_v1')){
  if(req.method==='HEAD'){
   res.writeHead(200,{'content-range':`*/${state.decision?1:0}`});return res.end();
  }
  if(url.searchParams.has('decision_id'))return sendJson(res,200,state.decision??{},
   {'content-range':'0-0/1'});
  return sendJson(res,200,state.decision?[state.decision]:[],
   {'content-range':`*/${state.decision?1:0}`});
 }
 if(url.pathname.startsWith('/rest/v1/orotitan_j0_events_v1'))
  return sendJson(res,200,[],{'content-range':'*/0'});
 return sendJson(res,404,{message:'local PostgREST fixture not found'});
});

const originalFetch=globalThis.fetch.bind(globalThis);
let upstreamPort=0;
let routePort=0;
let routeServer:ReturnType<typeof createServer>|undefined;
let gateGet:((request:NextRequest)=>Promise<Response>)|undefined;
let preparePost:((request:NextRequest)=>Promise<Response>)|undefined;
let acceptPost:((request:NextRequest)=>Promise<Response>)|undefined;
let ownerSessionGet:((request:NextRequest)=>Promise<Response>)|undefined;
let ownerOtpRequestPost:((request:NextRequest)=>Promise<Response>)|undefined;
let ownerOtpVerifyPost:((request:NextRequest)=>Promise<Response>)|undefined;
let ownerLogoutPost:((request:NextRequest)=>Promise<Response>)|undefined;
let clientFactory:(()=>import('@supabase/supabase-js').SupabaseClient)|undefined;
const ownerCookieJar=new Map<string,string>();
const ownerCookieObservations:Array<{path:string;value:string|undefined}>=[];
const environmentBefore=new Map<string,string|undefined>();
const envKeys=['NODE_ENV','VERCEL_ENV','VERCEL_PROJECT_ID','OROTITAN_J1_RUN_FACTORY_ENABLED','OROTITAN_C8_SOLO_OWNER_ENABLED',
 'OROTITAN_C8_J1_OWNER_AUTH_ENABLED','OROTITAN_C8_J1_AMENDMENT_RATIFIED',
 'OROTITAN_C8_READ_ONLY_ENABLED','OROTITAN_C8_ACCEPTANCE_GO_ENABLED',
 'OROTITAN_C8_OWNER_AUTH_URL','OROTITAN_C8_OWNER_AUTH_PUBLISHABLE_KEY',
 'OROTITAN_C8_SOLO_OWNER_USER_ID','OROTITAN_C8_J1_SOLO_AMENDMENT_REF',
 'OROTITAN_C8_J1_SOLO_AMENDMENT_SHA256','OROTITAN_EXPECTED_SUPABASE_PROJECT_REF',
 'OROTITAN_SHARED_INBOX_TEST_PROJECT_REF','OROTITAN_SHARED_INBOX_TEST_URL',
 'OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY','SUPABASE_SERVICE_ROLE_KEY',
 'NEXT_PUBLIC_SUPABASE_URL','ADMIN_PASSWORD','ADMIN_SESSION_SECRET',
 'OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED','OROTITAN_SHARED_INBOX_TEST_ENABLED'];

function adminToken():string{
 const payload=Buffer.from(JSON.stringify({v:1,iat:Date.now(),exp:Date.now()+3600000})).toString('base64url');
 const signature=createHmac('sha256',sessionSecret).update(payload).digest('base64url');
 return `${payload}.${signature}`;
}
async function listen(server:ReturnType<typeof createServer>):Promise<number>{
 await new Promise<void>((resolve,reject)=>{
  server.once('error',reject);server.listen(0,'127.0.0.1',()=>resolve());
 });
 const address=server.address();
 assert.ok(address&&typeof address!=='string');
 return address.port;
}
async function close(server:ReturnType<typeof createServer>|undefined){
 if(!server?.listening)return;
 await new Promise<void>((resolve,reject)=>server.close(error=>error?reject(error):resolve()));
}
function setOwnerCookieFromResponse(header:string){
 const [pair,...attributes]=header.split(';');
 const separator=pair.indexOf('=');
 if(separator<1||pair.slice(0,separator).trim()!=='orotitan_c8_owner_access_token')return;
 const value=pair.slice(separator+1).trim();
 const maxAge=attributes.find(attribute=>/^\s*max-age=/i.test(attribute));
 if(value===''||maxAge&&Number(maxAge.split('=')[1])===0)
  ownerCookieJar.delete('orotitan_c8_owner_access_token');
 else ownerCookieJar.set('orotitan_c8_owner_access_token',value);
}
async function routeRequest(method:'GET'|'POST',path:string,body?:unknown,adminAuthenticated=true){
 const headers=new Headers();
 const cookies:string[]=[];
 if(adminAuthenticated)cookies.push(`orotitan_admin_session=${adminToken()}`);
 const ownerCookie=ownerCookieJar.get('orotitan_c8_owner_access_token');
 if(ownerCookie&&path.startsWith('/admin/research-factory/control-tower/c8-gate'))
  cookies.push(`orotitan_c8_owner_access_token=${ownerCookie}`);
 if(cookies.length)headers.set('cookie',cookies.join('; '));
 if(method==='POST'){
  headers.set('origin',`http://127.0.0.1:${routePort}`);
  headers.set('content-type','application/json');
 }
 const response=await originalFetch(`http://127.0.0.1:${routePort}${path}`,{
  method,headers,body:method==='POST'?JSON.stringify(body??{}):undefined,
 });
 const setCookies=response.headers.getSetCookie?.()??[response.headers.get('set-cookie')??''];
 for(const cookie of setCookies)if(cookie)setOwnerCookieFromResponse(cookie);
 return {response,data:await response.json() as Record<string,unknown>};
}

test('J1 C8 routes and Supabase transport execute an isolated local SHADOW HTTP flow',async(t)=>{
 for(const name of envKeys)environmentBefore.set(name,process.env[name]);
 Object.assign(process.env,{NODE_ENV:'production',VERCEL_ENV:'preview',VERCEL_PROJECT_ID:'prj_wyMIRXRlKdiVRdblQl75apBIZgW0'});
 process.env.OROTITAN_C8_SOLO_OWNER_ENABLED='1';
 process.env.OROTITAN_C8_J1_OWNER_AUTH_ENABLED='1';
 process.env.OROTITAN_C8_J1_AMENDMENT_RATIFIED='1';
 process.env.OROTITAN_C8_OWNER_AUTH_URL=projectOrigin;
 process.env.OROTITAN_C8_OWNER_AUTH_PUBLISHABLE_KEY='sb_publishable_synthetic_local_test_key';
 process.env.OROTITAN_C8_SOLO_OWNER_USER_ID=ownerId;
 process.env.OROTITAN_C8_J1_SOLO_AMENDMENT_REF=amendmentRef;
 process.env.OROTITAN_C8_J1_SOLO_AMENDMENT_SHA256=amendmentSha;
 process.env.OROTITAN_EXPECTED_SUPABASE_PROJECT_REF='awgsurdyvsyolcgpnygh';
 process.env.OROTITAN_SHARED_INBOX_TEST_PROJECT_REF='awgsurdyvsyolcgpnygh';
 process.env.OROTITAN_SHARED_INBOX_TEST_URL=projectOrigin;
 process.env.OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY=serviceKey;
 process.env.SUPABASE_SERVICE_ROLE_KEY=serviceKey;
 process.env.NEXT_PUBLIC_SUPABASE_URL=projectOrigin;
 process.env.ADMIN_PASSWORD='synthetic-local-admin-password';
 process.env.ADMIN_SESSION_SECRET=sessionSecret;
 process.env.OROTITAN_C8_ACCEPTANCE_GO_ENABLED='1';
 delete process.env.OROTITAN_C8_READ_ONLY_ENABLED;
 delete process.env.OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED;
 delete process.env.OROTITAN_SHARED_INBOX_TEST_ENABLED;

 upstreamPort=await listen(upstreamServer);
 globalThis.fetch=async(input:RequestInfo|URL,init?:RequestInit)=>{
  const request=input instanceof Request?input:new Request(input,init);
  const url=new URL(request.url);
  let kind:string;
  if(url.origin===projectOrigin)kind='supabase';
  else if(url.origin==='https://raw.githubusercontent.com'&&
    url.pathname.startsWith('/robzer13/indice_nexus/'))kind='github';
  else if(url.protocol==='http:'&&['127.0.0.1','localhost'].includes(url.hostname))
   return originalFetch(input,init);
  else throw new Error('C8_HTTP_TEST_REMOTE_FETCH_BLOCKED');
  const headers=new Headers(request.headers);headers.set('x-c8-test-kind',kind);
  const forwardedInit:RequestInit&{duplex?:'half'}={
   method:request.method,headers,redirect:'error',signal:request.signal,
  };
  if(request.method!=='GET'&&request.method!=='HEAD'&&request.body){
   forwardedInit.body=request.body;forwardedInit.duplex='half';
  }
  return originalFetch(new Request(`http://127.0.0.1:${upstreamPort}${url.pathname}${url.search}`,
   forwardedInit));
 };

 const routeState=globalThis as typeof globalThis&{__c8HttpCookies?:Record<string,string>};
 routeServer=createServer(async(req,res)=>{
  try{
   const incomingCookies=readCookieHeader(req.headers.cookie);
   routeState.__c8HttpCookies=incomingCookies;
   const chunks:Buffer[]=[];
   for await(const chunk of req)chunks.push(Buffer.isBuffer(chunk)?chunk:Buffer.from(chunk));
   const rawBody=Buffer.concat(chunks);
   const headers=new Headers();
   for(const [name,value] of Object.entries(req.headers)){
    if(Array.isArray(value))headers.set(name,value.join(', '));
    else if(value!==undefined)headers.set(name,value);
   }
   const method=req.method==='POST'?'POST':'GET';
   const request=new Request(`http://127.0.0.1:${routePort}${req.url??'/'}`,{
    method,headers,body:method==='POST'?rawBody:undefined,
   }) as NextRequest;
   let response:Response;
   const path=new URL(request.url).pathname;
   if(path.startsWith('/admin/research-factory/control-tower/c8-gate/owner-session'))
    ownerCookieObservations.push({path,value:incomingCookies.orotitan_c8_owner_access_token});
   if(path==='/admin/research-factory/control-tower/c8-gate')response=await gateGet!(request);
   else if(path==='/admin/research-factory/control-tower/c8-gate/prepare')response=await preparePost!(request);
   else if(path==='/admin/research-factory/control-tower/c8-gate/accept')response=await acceptPost!(request);
   else if(path==='/admin/research-factory/control-tower/c8-gate/owner-session')response=await ownerSessionGet!(request);
   else if(path==='/admin/research-factory/control-tower/c8-gate/owner-session/request')response=await ownerOtpRequestPost!(request);
   else if(path==='/admin/research-factory/control-tower/c8-gate/owner-session/verify')response=await ownerOtpVerifyPost!(request);
   else if(path==='/admin/research-factory/control-tower/c8-gate/owner-session/logout')response=await ownerLogoutPost!(request);
   else response=new Response('not found',{status:404});
   for(const [name,value] of response.headers)res.setHeader(name,value);
   const bytes=Buffer.from(await response.arrayBuffer());res.writeHead(response.status);res.end(bytes);
  }catch{res.writeHead(500,{'content-type':'application/json'});res.end('{"error":"LOCAL_ROUTE_HARNESS_ERROR"}');}
 });
 routePort=await listen(routeServer);
 t.after(async()=>{
  await close(routeServer);await close(upstreamServer);
  globalThis.fetch=originalFetch;
  for(const name of envKeys){
   const value=environmentBefore.get(name);
   if(value===undefined)delete process.env[name];else process.env[name]=value;
  }
  delete routeState.__c8HttpCookies;
 });

 const [gate,prepare,accept,ownerSession,otpRequest,otpVerify,logout]=await Promise.all([
  import('../app/admin/research-factory/control-tower/c8-gate/route'),
  import('../app/admin/research-factory/control-tower/c8-gate/prepare/route'),
  import('../app/admin/research-factory/control-tower/c8-gate/accept/route'),
  import('../app/admin/research-factory/control-tower/c8-gate/owner-session/route'),
  import('../app/admin/research-factory/control-tower/c8-gate/owner-session/request/route'),
  import('../app/admin/research-factory/control-tower/c8-gate/owner-session/verify/route'),
  import('../app/admin/research-factory/control-tower/c8-gate/owner-session/logout/route'),
 ]);
 gateGet=gate.GET;preparePost=prepare.POST;acceptPost=accept.POST;
 ownerSessionGet=ownerSession.GET;ownerOtpRequestPost=otpRequest.POST;
 ownerOtpVerifyPost=otpVerify.POST;ownerLogoutPost=logout.POST;
 const service=await import('../lib/orotitan-equity/product/c8-shadow-service-client');
 clientFactory=service.getC8ShadowServiceClient;

 assert.equal(process.env.OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED,undefined);
 assert.equal(process.env.OROTITAN_SHARED_INBOX_TEST_ENABLED,undefined);
 const beforeAuth=upstreamCalls.length;
 const unauthorized=await routeRequest('GET','/admin/research-factory/control-tower/c8-gate?milestone=J1',undefined,false);
 assert.equal(unauthorized.response.status,401);
 assert.equal(upstreamCalls.length,beforeAuth);

 // Mixed B/READ_ONLY is denied before any fixture request.
 process.env.OROTITAN_C8_READ_ONLY_ENABLED='1';
 const beforeMixed=upstreamCalls.length;
 const mixed=await routeRequest('GET','/admin/research-factory/control-tower/c8-gate?milestone=J1');
 assert.equal(mixed.response.status,404);
 assert.equal(upstreamCalls.length,beforeMixed);
 assert.throws(()=>service.getC8ShadowServiceClient(),/C8_READ_ONLY_CONFIG_DENIED/);
 // Retain original positive read-only contract under exact A configuration.
 delete process.env.OROTITAN_C8_SOLO_OWNER_ENABLED;
 delete process.env.OROTITAN_C8_J1_OWNER_AUTH_ENABLED;
 delete process.env.OROTITAN_C8_J1_AMENDMENT_RATIFIED;
 process.env.OROTITAN_J1_RUN_FACTORY_ENABLED='1';
 process.env.OROTITAN_C8_ACCEPTANCE_GO_ENABLED='0';
 const read=await routeRequest('GET','/admin/research-factory/control-tower/c8-gate?milestone=J1');
 assert.equal(read.response.status,200);
 assert.equal(read.data.ok,true);
 assert.equal(read.data.stageStarted,false);
 const readRpc=upstreamCalls.findLast(call=>call.kind==='supabase'&&
  call.path.startsWith('/rest/v1/rpc/orotitan_j0_c8_read_gate_v1'));
 assert.ok(readRpc);
 assert.equal(readRpc.method,'POST');
 assert.deepEqual(JSON.parse(readRpc.body),{p_milestone:'J1'});
 const callsBeforeDenied=upstreamCalls.length;
 const readonlyClient=clientFactory();
 const getAttempt=await readonlyClient.rpc('orotitan_j0_c8_read_gate_v1',
  {p_milestone:'J1'},{get:true});
 assert.match(getAttempt.error?.message??'',/C8_SHADOW_TRANSPORT_DENIED/);
 const writeAttempt=await readonlyClient.rpc('orotitan_j1_c8_prepare_solo_review_v1',{});
 assert.match(writeAttempt.error?.message??'',/C8_SHADOW_TRANSPORT_DENIED/);
 const readonlyPrepare=await routeRequest('POST','/admin/research-factory/control-tower/c8-gate/prepare',{});
 assert.equal(readonlyPrepare.response.status,404);
 const callsBeforeReadonlyOtp=upstreamCalls.length;
 const readonlyOtp=await routeRequest('POST',
  '/admin/research-factory/control-tower/c8-gate/owner-session/request',
  {email:'owner@local.invalid',milestone:'J1'});
 assert.equal(readonlyOtp.response.status,404);
 assert.equal(upstreamCalls.length,callsBeforeReadonlyOtp);
 assert.equal(upstreamCalls.length,callsBeforeDenied);
 delete process.env.OROTITAN_C8_READ_ONLY_ENABLED;
 delete process.env.OROTITAN_J1_RUN_FACTORY_ENABLED;
 process.env.OROTITAN_C8_SOLO_OWNER_ENABLED='1';
 process.env.OROTITAN_C8_J1_OWNER_AUTH_ENABLED='1';
 process.env.OROTITAN_C8_J1_AMENDMENT_RATIFIED='1';
 process.env.OROTITAN_C8_ACCEPTANCE_GO_ENABLED='1';

 const narrowClient=clientFactory();
 const beforeResearch=upstreamCalls.length;
 process.env.OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED='1';
 process.env.OROTITAN_SHARED_INBOX_TEST_ENABLED='1';
 assert.throws(()=>service.getC8ShadowServiceClient(),/C8_SHADOW_CONFIG_DENIED/);
 const staleClientWrite=await narrowClient.rpc('orotitan_j1_c8_prepare_solo_review_v1',{}).retry(false);
 assert.match(staleClientWrite.error?.message??'',/C8_SHADOW_TRANSPORT_DENIED/);
 assert.equal(upstreamCalls.length,beforeResearch);
 delete process.env.OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED;
 delete process.env.OROTITAN_SHARED_INBOX_TEST_ENABLED;
 const broadWrite=await narrowClient.rpc('orotitan_j0_record_event_v1',{});
 assert.match(broadWrite.error?.message??'',/C8_SHADOW_TRANSPORT_DENIED/);
 const callsBeforeNarrowScope=upstreamCalls.length;
 const narrowJ0Read=await routeRequest('GET',
  '/admin/research-factory/control-tower/c8-gate?milestone=J0');
 assert.equal(narrowJ0Read.response.status,403);
 assert.equal(narrowJ0Read.data.error,'C8_SOLO_OWNER_SCOPE_ONLY');
 assert.equal(upstreamCalls.length,callsBeforeNarrowScope);

 const ownerSessionPath='/admin/research-factory/control-tower/c8-gate/owner-session';
 const unauthenticatedSession=await routeRequest('GET',ownerSessionPath+'?milestone=J1',undefined,false);
 assert.equal(unauthenticatedSession.response.status,200);
 assert.equal(unauthenticatedSession.data.authenticated,false);
 assert.equal(ownerCookieJar.size,0);
 const invalidJ0Otp=await routeRequest('POST',ownerSessionPath+'/request',
  {email:'owner@local.invalid',milestone:'J0'});
 assert.equal(invalidJ0Otp.response.status,403);
 assert.equal(invalidJ0Otp.data.error,'C8_SOLO_OWNER_SCOPE_ONLY');
 const otpRequested=await routeRequest('POST',ownerSessionPath+'/request',
  {email:'owner@local.invalid',milestone:'J1'});
 assert.equal(otpRequested.response.status,200);
 assert.equal(otpRequested.data.status,'OTP_REQUESTED');
 assert.equal(ownerCookieJar.size,0);
 const otpCall=upstreamCalls.findLast(call=>call.kind==='supabase'&&call.path==='/auth/v1/otp');
 assert.ok(otpCall);
 assert.equal(otpCall.method,'POST');
 const otpPayload=JSON.parse(otpCall.body) as {email?:unknown;create_user?:unknown};
 assert.equal(otpPayload.email,'owner@local.invalid');
 assert.equal(otpPayload.create_user,false);
 const sessionBeforeVerify=await routeRequest('GET',ownerSessionPath);
 assert.equal(sessionBeforeVerify.response.status,200);
 assert.equal(sessionBeforeVerify.data.authenticated,false);
 const invalidOtp=await routeRequest('POST',ownerSessionPath+'/verify',
  {email:'owner@local.invalid',token:'000000',milestone:'J1'});
 assert.equal(invalidOtp.response.status,401);
 assert.equal(invalidOtp.data.error,'OWNER_OTP_INVALID');
 assert.equal(ownerCookieJar.size,0);
 const wrongMilestoneVerify=await routeRequest('POST',ownerSessionPath+'/verify',
  {email:'owner@local.invalid',token:localOtp,milestone:'J0'});
 assert.equal(wrongMilestoneVerify.response.status,403);
 assert.equal(wrongMilestoneVerify.data.error,'C8_SOLO_OWNER_SCOPE_ONLY');
 const otpVerified=await routeRequest('POST',ownerSessionPath+'/verify',
  {email:'owner@local.invalid',token:localOtp,milestone:'J1'});
 assert.equal(otpVerified.response.status,200);
 assert.equal(otpVerified.data.status,'OWNER_ATTESTED');
 const setCookie=otpVerified.response.headers.get('set-cookie')??'';
 assert.match(setCookie,/orotitan_c8_owner_access_token=/);
 assert.match(setCookie,/httponly/i);
 assert.match(setCookie,/secure/i);
 assert.match(setCookie,/path=\/admin\/research-factory\/control-tower\/c8-gate/i);
 assert.equal(ownerCookieJar.get('orotitan_c8_owner_access_token'),localOwnerToken);
 const verifyCall=upstreamCalls.findLast(call=>call.kind==='supabase'&&call.path==='/auth/v1/verify');
 assert.ok(verifyCall);
 assert.equal(verifyCall.method,'POST');
 const verifyPayload=JSON.parse(verifyCall.body) as {email?:unknown;token?:unknown;type?:unknown};
 assert.equal(verifyPayload.email,'owner@local.invalid');
 assert.equal(verifyPayload.token,localOtp);
 assert.equal(verifyPayload.type,'email');
 const authenticatedSession=await routeRequest('GET',ownerSessionPath);
 assert.equal(authenticatedSession.response.status,200);
 assert.equal(authenticatedSession.data.authenticated,true);
 assert.equal(authenticatedSession.data.milestone,'J1');
 assert.ok(ownerCookieObservations.some(observation=>
  observation.path===ownerSessionPath+'/verify'&&observation.value===undefined));
 assert.ok(ownerCookieObservations.some(observation=>
  observation.path===ownerSessionPath&&observation.value===localOwnerToken));
 assert.ok(upstreamCalls.some(call=>call.kind==='supabase'&&call.method==='GET'&&
  call.path==='/auth/v1/user'));

 const evidenceIds=[
  '55555555-5555-4555-8555-555555555551','55555555-5555-4555-8555-555555555552',
  '55555555-5555-4555-8555-555555555553','55555555-5555-4555-8555-555555555554',
  '55555555-5555-4555-8555-555555555555','55555555-5555-4555-8555-555555555556',
  '55555555-5555-4555-8555-555555555557',
 ];
 const prepareBody={reviewKey:'orotitan:c8:review:j1-http-local',milestone:'J1',
  auditRef,auditSha256:createHash('sha256').update(auditBytes).digest('hex'),
  reviewerLabel:'Client text is ignored',evidenceEventIds:evidenceIds,
  governanceMode:'SOLO_OWNER',technicalReview};
 const standardDenied=await routeRequest('POST',
  '/admin/research-factory/control-tower/c8-gate/prepare',
  {...prepareBody,governanceMode:'STANDARD_TWO_PERSON'});
 assert.equal(standardDenied.response.status,403);
 assert.equal(standardDenied.data.error,'C8_SOLO_OWNER_SCOPE_ONLY');
 const prepared=await routeRequest('POST',
  '/admin/research-factory/control-tower/c8-gate/prepare',prepareBody);
 assert.equal(prepared.response.status,200);
 assert.equal(prepared.data.persistedReadbackVerified,true);
 assert.equal(prepared.data.accepted,false);
 assert.equal(prepared.data.stageStarted,false);
 assert.equal(prepared.data.published,false);
 assert.ok(upstreamCalls.some(call=>call.kind==='supabase'&&call.method==='POST'&&
  call.path==='/rest/v1/rpc/orotitan_j1_c8_prepare_solo_review_v1'));

 const acceptBody={decisionKey:'orotitan:c8:decision:j1-http-local',
  reviewId,reviewSha256:reviewSha,approverLabel:'Local test approver',
  consentPhrase:'ACCEPTER J1 SHADOW EN MODE SOLO',authorityRef:j1Authority,
  governanceMode:'SOLO_OWNER'};
 state.control.enabled=true;state.control.activation_authority_ref='GO_ACCEPT_J1_SOLO_OTHER_20261201';
 state.milestone.enabled=true;state.milestone.authority_ref=j1Authority;
 const globalDivergence=await routeRequest('POST',
  '/admin/research-factory/control-tower/c8-gate/accept',acceptBody);
 assert.equal(globalDivergence.response.status,409);
 assert.equal(globalDivergence.data.error,'J1_C8_GLOBAL_AUTHORITY_REF_INVALID');
 assert.equal(upstreamCalls.some(call=>call.path===
  '/rest/v1/rpc/orotitan_j1_c8_accept_solo_review_v1'),false);

 state.control.activation_authority_ref=j1Authority;
 state.milestone.authority_ref='GO_ACCEPT_J1_SOLO_OTHER_20261201';
 const milestoneDivergence=await routeRequest('POST',
  '/admin/research-factory/control-tower/c8-gate/accept',acceptBody);
 assert.equal(milestoneDivergence.response.status,423);
 assert.equal(upstreamCalls.some(call=>call.path===
  '/rest/v1/rpc/orotitan_j1_c8_accept_solo_review_v1'),false);

 state.milestone.authority_ref=j1Authority;
 const accepted=await routeRequest('POST',
  '/admin/research-factory/control-tower/c8-gate/accept',acceptBody);
 assert.equal(accepted.response.status,200);
 assert.equal(accepted.data.persistedReadbackVerified,true);
 assert.equal(accepted.data.accepted,true);
 assert.equal(accepted.data.scope,'SHADOW_ONLY');
 assert.equal(accepted.data.stageStarted,false);
 assert.equal(accepted.data.published,false);
 assert.equal(upstreamCalls.some(call=>call.kind==='supabase'&&call.method==='POST'&&
  call.path==='/rest/v1/rpc/orotitan_j1_c8_accept_solo_review_v1'),true);
 assert.equal(upstreamCalls.some(call=>call.kind==='github'&&
  call.path.includes('/OROTITAN_J1_SOLO_OWNER_GOVERNANCE_AMENDMENT_V1_1.md')),true);
 const beforeLogout=upstreamCalls.filter(call=>call.path==='/auth/v1/user').length;
 const loggedOut=await routeRequest('POST',ownerSessionPath+'/logout');
 assert.equal(loggedOut.response.status,200);
 assert.equal(loggedOut.data.status,'SIGNED_OUT');
 assert.match(loggedOut.response.headers.get('set-cookie')??'',/max-age=0/i);
 assert.equal(ownerCookieJar.has('orotitan_c8_owner_access_token'),false);
 const sessionAfterLogout=await routeRequest('GET',ownerSessionPath);
 assert.equal(sessionAfterLogout.response.status,200);
 assert.equal(sessionAfterLogout.data.authenticated,false);
 assert.equal(upstreamCalls.filter(call=>call.path==='/auth/v1/user').length,beforeLogout);
 assert.equal(ownerCookieObservations.at(-1)?.value,undefined);
 assert.ok(upstreamCalls.every(call=>call.kind==='github'||call.kind==='supabase'));
});
