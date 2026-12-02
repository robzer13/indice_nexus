import 'server-only';
import {createClient} from '@supabase/supabase-js';
import {
  isHostedJ1RunFactoryEnabled,
  SHADOW_RESEARCH_ORIGIN,
} from './hosted-shadow-research-gate';
import {createJ1RunFactoryTransportFetch} from './runfactory-j1-shadow-transport';

/** Only the J0 gate read and V3.1 atomic INITIAL RPC are admitted; no stage or Research writes. */
export function getJ1RunFactoryShadowClient() {
  if(!isHostedJ1RunFactoryEnabled(process.env))
    throw Error('J1_SHADOW_CONFIG_DENIED');
  return createClient(SHADOW_RESEARCH_ORIGIN,
    process.env.OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY!,{
      auth:{persistSession:false,autoRefreshToken:false,detectSessionInUrl:false},
      global:{fetch:createJ1RunFactoryTransportFetch(fetch,process.env)},
    });
}
