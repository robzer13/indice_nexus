import {createClient} from '@supabase/supabase-js';
import {pgrstClockSkewRetryFetch} from '../../supabase/pgrst-clock-retry';
import {
 isHostedJ2ResearchPreviewEnabled,
 isJ2ResearchTransportRequestAllowed,
 SHADOW_RESEARCH_ORIGIN,
 type HostedShadowEnv,
} from './hosted-shadow-research-gate';

/** Enforces the fixed SHADOW origin and the method/path/body allowlist before
 * forwarding requests. The retry wrapper can replay GET/HEAD reads only. */
export function createJ2ResearchTransportFetch(
 baseFetch:typeof fetch,
 env:HostedShadowEnv,
):typeof fetch{
 const safeRead=pgrstClockSkewRetryFetch(baseFetch,SHADOW_RESEARCH_ORIGIN);
 return async(input,init)=>{
  const request=input instanceof Request?input:null;
  const urlText=request?.url??(input instanceof URL?input.href:String(input));
  const url=new URL(urlText);
  const method=(init?.method??request?.method??'GET').toUpperCase();
  let body:string|undefined;
  if(typeof init?.body==='string')body=init.body;
  else if(init?.body===undefined&&request?.body!==null&&request?.body!==undefined)
   body=await request.clone().text();
  const headers=new Headers(request?.headers);
  if(init?.headers){
   new Headers(init.headers).forEach((value,key)=>headers.set(key,value));
  }
  if(url.pathname==='/rest/v1/rpc/orotitan_j0_c8_read_gate_v1'&&
     headers.get('content-type')?.split(';')[0].trim().toLowerCase()!==
      'application/json')
   throw Error('J2_RESEARCH_STAGE_START_TRANSPORT_DENIED');
  if(!isJ2ResearchTransportRequestAllowed(method,url.href,env,body))
   throw Error('J2_RESEARCH_STAGE_START_TRANSPORT_DENIED');
  return safeRead(input,{...init,redirect:'error'});
 };
}

/** Builds the real Supabase client while allowing local HTTP fixtures to be
 * supplied as its final fetch implementation in tests. Production passes the
 * platform fetch and always targets the fixed SHADOW project. */
export function createJ2ResearchStageStartShadowClient(
 baseFetch:typeof fetch=fetch,
 env:HostedShadowEnv=process.env,
){
 if(!isHostedJ2ResearchPreviewEnabled(env))
  throw Error('J2_RESEARCH_PREVIEW_CONFIG_DENIED');
 return createClient(SHADOW_RESEARCH_ORIGIN,
  env.OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY!,{
   auth:{persistSession:false,autoRefreshToken:false,detectSessionInUrl:false},
   global:{fetch:createJ2ResearchTransportFetch(baseFetch,env)},
  });
}
