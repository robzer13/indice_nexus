import 'server-only';
import {createClient} from '@supabase/supabase-js';
import {
 isHostedJ2ResearchPreviewEnabled,
 SHADOW_RESEARCH_ORIGIN,
} from './hosted-shadow-research-gate';
import {createJ2ResearchTransportFetch} from
 './runfactory-j2-stage-start-shadow-transport';

/** No client request may supply a backend or credential. This client is only
 * mounted on the isolated J2 SHADOW Preview. */
export function getJ2ResearchStageStartShadowClient(){
 if(!isHostedJ2ResearchPreviewEnabled(process.env))
  throw Error('J2_RESEARCH_PREVIEW_CONFIG_DENIED');
 return createClient(SHADOW_RESEARCH_ORIGIN,
  process.env.OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY!,{
   auth:{persistSession:false,autoRefreshToken:false,detectSessionInUrl:false},
   global:{fetch:createJ2ResearchTransportFetch(fetch,process.env)},
  });
}
