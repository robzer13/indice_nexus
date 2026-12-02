import {pgrstClockSkewRetryFetch} from '@/lib/supabase/pgrst-clock-retry';
import {
 isHostedJ1RunFactoryEnabled,
 SHADOW_RESEARCH_ORIGIN,
 type HostedShadowEnv,
} from './hosted-shadow-research-gate';

const readOnlyRegistryPaths=new Set([
 '/rest/v1/issuers','/rest/v1/securities','/rest/v1/research_dossiers',
 '/rest/v1/research_snapshots','/rest/v1/orotitan_runs',
 '/rest/v1/orotitan_run_events','/rest/v1/orotitan_run_stages',
 '/rest/v1/orotitan_p0e_run_admission_receipts_v1',
]);
const gatePath='/rest/v1/rpc/orotitan_j0_c8_read_gate_v1';
const createInitialPath='/rest/v1/rpc/orotitan_shadow_create_initial_run_v3_1';
const exactJ0Body='{"p_milestone":"J0"}';

function exactJ0GatePost(
 method:string,url:URL,body:string|undefined,contentType:string|null,
):boolean{
 return method==='POST'&&url.pathname===gatePath&&url.search===''&&
  body===exactJ0Body&&
  contentType?.split(';')[0]?.trim().toLowerCase()==='application/json';
}

/** Fixed-SHADOW J1 transport. J0 is the only gate read allowed here, and it
 * uses the exact POST body qualified in P3.1-B. All other RPCs are denied. */
export function createJ1RunFactoryTransportFetch(
 baseFetch:typeof fetch,env:HostedShadowEnv,
):typeof fetch{
 const safeRead=pgrstClockSkewRetryFetch(baseFetch,SHADOW_RESEARCH_ORIGIN);
 return async(input,init)=>{
  const request=input instanceof Request?input:null;
  const url=new URL(request?.url??
   (input instanceof URL?input.href:String(input)));
  const method=(init?.method??request?.method??'GET').toUpperCase();
  const headers=new Headers(request?.headers);
  if(init?.headers)
   new Headers(init.headers).forEach((value,key)=>headers.set(key,value));
  let body:string|undefined;
  if(typeof init?.body==='string')body=init.body;
  else if(init?.body===undefined&&request?.body!==null&&request?.body!==undefined)
   body=await request.clone().text();
  const readAllowed=(method==='GET'||method==='HEAD')&&
   readOnlyRegistryPaths.has(url.pathname);
  const gateRead=exactJ0GatePost(method,url,body,headers.get('content-type'));
  const runAdmission=method==='POST'&&url.pathname===createInitialPath&&
   url.search==='';
  if(!isHostedJ1RunFactoryEnabled(env)||
     url.origin!==SHADOW_RESEARCH_ORIGIN||url.username||url.password||url.hash||
     !(readAllowed||gateRead||runAdmission))
   throw Error('J1_SHADOW_TRANSPORT_DENIED');
  // The retry wrapper inspects GET/HEAD only. RPC POSTs are never replayed.
  return safeRead(input,{...init,redirect:'error'});
 };
}
