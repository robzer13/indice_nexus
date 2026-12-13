/** F09: pure server-side policy. No credentials are returned or logged. */
export type ExecutionEnv = Readonly<Record<string, string | undefined>>;
export type ExecutionProfile = 'A_SHADOW' | 'B_SHADOW' | 'LEGACY_PRODUCTION' | 'DENIED';
const SHADOW_REF = 'awgsurdyvsyolcgpnygh';
const PRODUCTION_REF = 'cugpgtzygqqlxetyeven';
const SHADOW_ORIGIN = `https://${SHADOW_REF}.supabase.co`;
const PRODUCTION_ORIGIN = `https://${PRODUCTION_REF}.supabase.co`;
const J1_PROJECT = 'prj_wyMIRXRlKdiVRdblQl75apBIZgW0';
// Explicit legacy project identity; production remains outside this patch rollout.
const LEGACY_PRODUCTION_PROJECT = 'prj_QcAsJTaDFVFVgrF2kMeC2vVftmhp';
const exactOrigin = (value: string | undefined, origin: string): boolean =>
  value === origin || value === `${origin}/`;
const absent = (e: ExecutionEnv, names: readonly string[]): boolean =>
  names.every(name => e[name] === undefined);
const shadowFlags = [
  'OROTITAN_HOSTED_SHADOW_RESEARCH_ENABLED', 'OROTITAN_SHARED_INBOX_TEST_ENABLED',
  'OROTITAN_HOSTED_SHADOW_ONBOARDING_ONLY_ENABLED',
  'OROTITAN_J2_RESEARCH_STAGE_START_ENABLED', 'OROTITAN_J2_STAGE_START_RUNTIME_GO',
  'OROTITAN_J2_STAGE_START_PROJECT_ID',
] as const;
const ownerFlags = [
  'OROTITAN_C8_SOLO_OWNER_ENABLED', 'OROTITAN_C8_J1_OWNER_AUTH_ENABLED',
  'OROTITAN_C8_J1_AMENDMENT_RATIFIED', 'OROTITAN_C8_OWNER_AUTH_ENABLED',
  'OROTITAN_C8_SOLO_AMENDMENT_RATIFIED',
] as const;
export function classifyExecutionProfile(e: ExecutionEnv): ExecutionProfile {
  // An absent or misspelled SHADOW flag is never production authority.
  const shadowMarker = Object.keys(e).some(k => e[k] !== undefined &&
    /^(OROTITAN_C8_|OROTITAN_J1_|OROTITAN_J2_|OROTITAN_HOSTED_SHADOW_|OROTITAN_SHARED_INBOX_TEST_)/.test(k));
  if (e.NODE_ENV === 'production' && e.VERCEL_ENV === 'production' &&
      exactOrigin(e.NEXT_PUBLIC_SUPABASE_URL, PRODUCTION_ORIGIN) && !shadowMarker &&
      (e.OROTITAN_EXPECTED_SUPABASE_PROJECT_REF === undefined ||
       e.OROTITAN_EXPECTED_SUPABASE_PROJECT_REF === PRODUCTION_REF) &&
      e.VERCEL_PROJECT_ID === LEGACY_PRODUCTION_PROJECT) return 'LEGACY_PRODUCTION';
  const serviceKey = e.OROTITAN_SHARED_INBOX_TEST_SERVICE_KEY;
  if (e.NODE_ENV !== 'production' || e.VERCEL_ENV !== 'preview' ||
      e.VERCEL_PROJECT_ID !== J1_PROJECT ||
      !exactOrigin(e.NEXT_PUBLIC_SUPABASE_URL, SHADOW_ORIGIN) ||
      !exactOrigin(e.OROTITAN_SHARED_INBOX_TEST_URL, SHADOW_ORIGIN) ||
      e.OROTITAN_EXPECTED_SUPABASE_PROJECT_REF !== SHADOW_REF ||
      e.OROTITAN_SHARED_INBOX_TEST_PROJECT_REF !== SHADOW_REF ||
      !serviceKey || serviceKey.length < 40 || serviceKey !== e.SUPABASE_SERVICE_ROLE_KEY ||
      (e.ADMIN_PASSWORD?.length ?? 0) < 16 || (e.ADMIN_SESSION_SECRET?.trim().length ?? 0) < 32 ||
      !absent(e, shadowFlags)) return 'DENIED';
  if (e.OROTITAN_C8_READ_ONLY_ENABLED === '1' &&
      e.OROTITAN_J1_RUN_FACTORY_ENABLED === '1' &&
      e.OROTITAN_C8_ACCEPTANCE_GO_ENABLED === '0' && absent(e, ownerFlags)) return 'A_SHADOW';
  if (e.OROTITAN_C8_READ_ONLY_ENABLED === undefined &&
      e.OROTITAN_J1_RUN_FACTORY_ENABLED === undefined &&
      e.OROTITAN_C8_SOLO_OWNER_ENABLED === '1' &&
      e.OROTITAN_C8_J1_OWNER_AUTH_ENABLED === '1' &&
      e.OROTITAN_C8_J1_AMENDMENT_RATIFIED === '1' &&
      absent(e, ['OROTITAN_C8_OWNER_AUTH_ENABLED','OROTITAN_C8_SOLO_AMENDMENT_RATIFIED']) &&
      (e.OROTITAN_C8_ACCEPTANCE_GO_ENABLED === '0' || e.OROTITAN_C8_ACCEPTANCE_GO_ENABLED === '1')) return 'B_SHADOW';
  return 'DENIED';
}
export function assertLegacyMutationAllowed(e: ExecutionEnv): void {
  if (classifyExecutionProfile(e) !== 'LEGACY_PRODUCTION') throw Error('F09_LEGACY_MUTATION_DENIED');
}
export function assertGenericSupabaseContext(e: ExecutionEnv): void {
  if (classifyExecutionProfile(e) === 'DENIED') throw Error('F09_GENERIC_CONTEXT_DENIED');
}
// Individually enumerated REST relations from observed generic readers.
// This is an application read allowlist, not a SQL privilege boundary.
const readPaths = new Set([
  'companies', 'latest_company_state', 'market_prices', 'market_sync_runs',
  'issuers', 'securities', 'legacy_company_identity_map', 'research_dossiers',
  'research_snapshots', 'orotitan_current_reference_run_v1', 'orotitan_runs',
  'orotitan_run_stages', 'orotitan_run_events', 'orotitan_artifacts',
  'paper_portfolios', 'paper_policy_versions', 'paper_positions', 'paper_signals', 'paper_fills',
].map(name => `/rest/v1/${name}`));
const overrideHeaders = ['x-http-method-override','x-http-method','x-method-override','x-original-method'];
export function guardedGenericSupabaseFetch(baseFetch: typeof fetch, e: ExecutionEnv): typeof fetch {
  return async (input, init) => {
    const profile = classifyExecutionProfile(e);
    if (profile === 'DENIED') throw Error('F09_GENERIC_CONTEXT_DENIED');
    if (profile === 'LEGACY_PRODUCTION') return baseFetch(input, init);
    const method = (init?.method ?? (input instanceof Request ? input.method : 'GET')).toUpperCase();
    let url: URL;
    try { url = new URL(input instanceof Request ? input.url : String(input)); }
    catch { throw Error('F09_GENERIC_TRANSPORT_DENIED'); }
    const headers = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined));
    if ((method !== 'GET' && method !== 'HEAD') || url.origin !== SHADOW_ORIGIN ||
        url.username || url.password || url.hash || !readPaths.has(url.pathname) ||
        overrideHeaders.some(name => headers.has(name)) || init?.body != null ||
        (input instanceof Request && input.body !== null)) throw Error('F09_GENERIC_TRANSPORT_DENIED');
    return baseFetch(input, {...init, redirect: 'error'});
  };
}
