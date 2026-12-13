/**
 * Standalone, fail-closed gate for the single authorized hosted Research intake
 * PREVIEW on the existing SHADOW Supabase project.
 *
 * This is a request-receipt UI only. No Research run or publication privileges.
 * Never accept arbitrary project refs in hosted deployments.
 */
import { classifyExecutionProfile } from './shadow-execution-policy';

export type HostedShadowEnv = Readonly<Record<string, string | undefined>>;

export const SHADOW_RESEARCH_PROJECT_REF = 'awgsurdyvsyolcgpnygh';
export const SHADOW_RESEARCH_ORIGIN =
  'https://awgsurdyvsyolcgpnygh.supabase.co';

/** Presence reserves the deployment for C8; malformed values never fall back to Research. */
export function isC8ReadOnlyRequested(env: HostedShadowEnv): boolean {
  return env.OROTITAN_C8_READ_ONLY_ENABLED !== undefined;
}

export function assertOutsideC8ReadOnly(env: HostedShadowEnv): void {
  if (isC8ReadOnlyRequested(env)) throw new Error('C8_READ_ONLY_MUTATION_DENIED');
}

export function isHostedC8ReadOnlyEnabled(env: HostedShadowEnv): boolean {
  return classifyExecutionProfile(env) === 'A_SHADOW';
}

/**
 * Narrow J1 SOLO_OWNER operation mode. It is independent of the wider hosted
 * Research intake switch and is never writable while C8 READ_ONLY is present.
 */
export function isHostedC8SoloOwnerEnabled(env: HostedShadowEnv): boolean {
  return classifyExecutionProfile(env) === 'B_SHADOW';
}

export function isHostedShadowResearchEnabled(env: HostedShadowEnv): boolean {
  // Historical intake is not an authorized runtime of either J1 candidate.
  void env;
  return false;
}
