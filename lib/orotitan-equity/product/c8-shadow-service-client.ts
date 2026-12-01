import 'server-only';
import {createClient} from '@supabase/supabase-js';
import {
  isC8ReadOnlyRequested,
  isHostedC8ReadOnlyEnabled,
  isHostedC8SoloOwnerEnabled,
  isHostedShadowResearchEnabled,
  SHADOW_RESEARCH_ORIGIN,
} from './hosted-shadow-research-gate';

const readPaths=new Set([
  '/rest/v1/orotitan_j0_c8_acceptance_control_v1',
  '/rest/v1/orotitan_j0_c8_milestone_activation_v1',
  '/rest/v1/orotitan_j0_c8_milestones_v1',
  '/rest/v1/orotitan_j0_events_v1',
  '/rest/v1/orotitan_j0_c8_reviews_v1',
  '/rest/v1/orotitan_j0_c8_decisions_v1',
]);
const writeRpcs=new Set([
  'orotitan_j0_c8_prepare_review_v1',
  'orotitan_j0_c8_accept_review_v1',
  'orotitan_j0_record_event_v1',
  'orotitan_j1_c8_prepare_solo_review_v1',
  'orotitan_j1_c8_prepare_standard_review_v1',
  'orotitan_j1_c8_accept_solo_review_v1',
  'orotitan_j1_c8_accept_standard_review_v1',
]);
const soloOwnerWriteRpcs=new Set([
  'orotitan_j1_c8_prepare_solo_review_v1',
  'orotitan_j1_c8_accept_solo_review_v1',
]);

function methodOf(input:RequestInfo|URL,init?:RequestInit):string {
  return (init?.method??(input instanceof Request?input.method:'GET')).toUpperCase();
}

function urlOf(input:RequestInfo|URL):URL {
  return new URL(typeof input==='string'?input:
    input instanceof URL?input.href:input.url);
}

/** Fixed-SHADOW C8 transport; no caller-controlled host or non-gate RPC can pass. */
export function getC8ShadowServiceClient(){
  const readonly=isC8ReadOnlyRequested(process.env);
  const c8SoloOwner=isHostedC8SoloOwnerEnabled(process.env);
  const hostedResearch=isHostedShadowResearchEnabled(process.env);
  if(readonly&&!isHostedC8ReadOnlyEnabled(process.env))
    throw Error('C8_READ_ONLY_CONFIG_DENIED');
  if(!readonly&&!hostedResearch&&!c8SoloOwner)
    throw Error('C8_SHADOW_CONFIG_DENIED');
  const key=process.env.OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY;
  if(!key||key.length<40)throw Error('C8_SHADOW_SERVICE_KEY_REQUIRED');
  return createClient(SHADOW_RESEARCH_ORIGIN,key,{
    auth:{persistSession:false,autoRefreshToken:false,detectSessionInUrl:false},
    global:{fetch:async(input,init)=>{
      const url=urlOf(input);
      const method=methodOf(input,init);
      const readRpc=url.pathname==='/rest/v1/rpc/orotitan_j0_c8_read_gate_v1'&&
        method==='POST'&&
        [...url.searchParams.keys()].every(k=>k==='p_milestone')&&
        (!url.searchParams.has('p_milestone')||
          /^J[0-8]$/.test(url.searchParams.get('p_milestone')??''));
      const tableRead=readPaths.has(url.pathname)&&['GET','HEAD'].includes(method);
      const writeRpc=url.pathname.startsWith('/rest/v1/rpc/')&&method==='POST'&&
        (hostedResearch
          ?writeRpcs.has(url.pathname.slice('/rest/v1/rpc/'.length))
          :c8SoloOwner&&soloOwnerWriteRpcs.has(url.pathname.slice('/rest/v1/rpc/'.length)));
      const enabled=readonly?isHostedC8ReadOnlyEnabled(process.env):
        hostedResearch||c8SoloOwner;
      if(!enabled||url.origin!==SHADOW_RESEARCH_ORIGIN||url.username||url.password||
        !(tableRead||readRpc||(!readonly&&writeRpc)))
        throw Error('C8_SHADOW_TRANSPORT_DENIED');
      return fetch(input,{...init,redirect:'error'});
    }},
  });
}
