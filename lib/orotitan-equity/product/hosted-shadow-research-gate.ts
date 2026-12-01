/**
 * Standalone, fail-closed gate for the single authorized hosted Research intake
 * PREVIEW on the existing SHADOW Supabase project.
 *
 * This is a request-receipt UI only. No Research run or publication privileges.
 * Never accept arbitrary project refs in hosted deployments.
 */
export type HostedShadowEnv = Readonly<Record<string, string | undefined>>;

export const SHADOW_RESEARCH_PROJECT_REF = 'awgsurdyvsyolcgpnygh';
export const SHADOW_RESEARCH_ORIGIN =
  'https://awgsurdyvsyolcgpnygh.supabase.co';
/** Existing isolated J2 SHADOW Preview; Vercel metadata confirmed this project
 * currently serves commit e2f4a1898f5e4c60f6da98497f2c875e76aea760. */
export const J2_RESEARCH_PREVIEW_PROJECT_ID='prj_RBi6Sw0XcL0AbxSHVfoTwDkyQAHE';
/** Separate existing J1 identity preview; J2 stage-start may never run there. */
export const J1_IDENTITY_PREVIEW_PROJECT_ID='prj_wyMIRXRlKdiVRdblQl75apBIZgW0';

/** Presence reserves the deployment for C8; malformed values never fall back to Research. */
export function isC8ReadOnlyRequested(env: HostedShadowEnv): boolean {
  return env.OROTITAN_C8_READ_ONLY_ENABLED !== undefined;
}

export function assertOutsideC8ReadOnly(env: HostedShadowEnv): void {
  if (isC8ReadOnlyRequested(env)) throw new Error('C8_READ_ONLY_MUTATION_DENIED');
}

function isHostedShadowConfigurationValid(env: HostedShadowEnv): boolean {
  const secret = env.OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY;
  const appSecret = env.SUPABASE_SERVICE_ROLE_KEY;
  const appUrl = env.NEXT_PUBLIC_SUPABASE_URL;
  const sharedUrl = env.OROTITAN_SHARED_INBOX_TEST_URL;

  return env.NODE_ENV === 'production' &&
    env.VERCEL_ENV === 'preview' &&
    env.OROTITAN_SHARED_INBOX_TEST_PROJECT_REF === SHADOW_RESEARCH_PROJECT_REF &&
    env.OROTITAN_EXPECTED_SUPABASE_PROJECT_REF === SHADOW_RESEARCH_PROJECT_REF &&
    // Require BOTH the ordinary Screener client and Research intake client
    // to target SHADOW, not the existing production-linked Preview env.
    (appUrl === SHADOW_RESEARCH_ORIGIN || appUrl === SHADOW_RESEARCH_ORIGIN + '/') &&
    (sharedUrl === SHADOW_RESEARCH_ORIGIN || sharedUrl === SHADOW_RESEARCH_ORIGIN + '/') &&
    typeof secret === 'string' && secret.length >= 40 &&
    // Prevent a split credential context where the rest of the app can still
    // use a production service_role client while Research uses SHADOW.
    appSecret === secret &&
    typeof env.ADMIN_PASSWORD === 'string' && env.ADMIN_PASSWORD.length >= 16 &&
    typeof env.ADMIN_SESSION_SECRET === 'string' &&
    env.ADMIN_SESSION_SECRET.length >= 32;
}

export function isHostedC8ReadOnlyEnabled(env: HostedShadowEnv): boolean {
  return env.OROTITAN_C8_READ_ONLY_ENABLED === '1' &&
    isHostedShadowConfigurationValid(env);
}

export function isHostedShadowResearchEnabled(env: HostedShadowEnv): boolean {
  return !isC8ReadOnlyRequested(env) &&
    env.OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED === '1' &&
    env.OROTITAN_SHARED_INBOX_TEST_ENABLED === '1' &&
    isHostedShadowConfigurationValid(env);
}


/**
 * J1-only exception inside a C8-isolated SHADOW Preview.
 * This does not enable Research, stages, artifact writes, or publication.
 * The transport-level allowlist is enforced separately by the J1 client.
 */
export function isHostedJ1RunFactoryEnabled(env: HostedShadowEnv): boolean {
  return env.OROTITAN_J1_RUN_FACTORY_ENABLED === '1' &&
    env.OROTITAN_C8_ACCEPTANCE_GO_ENABLED === '0' &&
    isHostedC8ReadOnlyEnabled(env);
}

/** Separate J2-only Preview gate. J1/C8 must never inherit stage-start
 * privileges. An isolated Vercel project ID must be explicitly configured
 * and must not be the existing J1/C8 project.
 * A successful preflight alone cannot satisfy this configuration gate.
 */
export function isHostedJ2ResearchPreviewEnabled(env:HostedShadowEnv):boolean{
 const isolatedProjectId=env.OROTITAN_J2_STAGE_START_PROJECT_ID;
 return env.OROTITAN_J2_RESEARCH_STAGE_START_ENABLED==='1' &&
  env.OROTITAN_C8_READ_ONLY_ENABLED===undefined &&
  env.OROTITAN_J1_RUN_FACTORY_ENABLED===undefined &&
  env.OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED===undefined &&
  env.OROTITAN_SHARED_INBOX_TEST_ENABLED===undefined &&
  isolatedProjectId===J2_RESEARCH_PREVIEW_PROJECT_ID &&
  env.VERCEL_PROJECT_ID===isolatedProjectId &&
  isHostedShadowConfigurationValid(env);
}

/** The separate write lock is explicit; a read-only J2 Preview
 * cannot execute the stage-start RPC unless BOTH gates are present. */
export function isHostedJ2ResearchStageStartEnabled(env:HostedShadowEnv):boolean{
 return isHostedJ2ResearchPreviewEnabled(env) &&
  env.OROTITAN_J2_STAGE_START_RUNTIME_GO==='1';
}

const J2_READ_ONLY_PATHS=new Set([
 '/rest/v1/issuers','/rest/v1/securities','/rest/v1/research_dossiers',
 '/rest/v1/research_snapshots','/rest/v1/orotitan_runs',
 '/rest/v1/orotitan_run_events','/rest/v1/orotitan_run_stages',
 '/rest/v1/orotitan_p0e_run_admission_receipts_v1',
]);

function exactGateReadBody(body:string|undefined):boolean{
 if(typeof body!=='string')return false;
 try{
  const parsed:unknown=JSON.parse(body);
  if(!parsed||typeof parsed!=='object'||Array.isArray(parsed))return false;
  const record=parsed as Record<string,unknown>;
  if(Object.keys(record).length!==1||
     Object.keys(record)[0]!=='p_milestone'||
     (record.p_milestone!=='J0'&&record.p_milestone!=='J1'))return false;
  // Supabase's RPC serializer emits this exact form. Requiring it also rejects
  // duplicate JSON keys instead of letting JSON.parse silently pick one.
  return JSON.stringify(record)===body;
 }catch{return false;}
}

/** Server transport allowlist: Registry reads, POST-only J0/J1 gate reads,
 * or one exact stage-start RPC. Callers cannot choose a backend or widen it. */
export function isJ2ResearchTransportRequestAllowed(
 method:string,urlText:string,env:HostedShadowEnv,body?:string,
):boolean{
 let url:URL;
 try{url=new URL(urlText);}catch{return false;}
 if(!isHostedJ2ResearchPreviewEnabled(env)||
    url.origin!==SHADOW_RESEARCH_ORIGIN||url.username||url.password||url.hash)
  return false;
 const verb=method.toUpperCase();
 const read=(verb==='GET'||verb==='HEAD')&&
  J2_READ_ONLY_PATHS.has(url.pathname);
 const gateRead=verb==='POST'&&url.search===''&&
  url.pathname==='/rest/v1/rpc/orotitan_j0_c8_read_gate_v1'&&
  exactGateReadBody(body);
 const stageStart=isHostedJ2ResearchStageStartEnabled(env)&&
  verb==='POST'&&url.search===''&&
  url.pathname==='/rest/v1/rpc/start_orotitan_stage';
 return read||gateRead||stageStart;
}
