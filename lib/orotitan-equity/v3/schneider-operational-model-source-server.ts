import "server-only";

import { requireAdminSession } from "../../auth/admin-session";
import { readServerImmutableArtifactBytes } from "./pilotage-trusted-loader-server";
import { SCHNEIDER_OPERATIONAL_MODEL_PIN } from "./schneider-operational-model-pin";
import { readPinnedPrivateGitSource, PrivateGitSourceReadError } from "./schneider-operational-model-source";

export async function loadSchneiderOperationalModelBytes(): Promise<Uint8Array> {
  try {
    await requireAdminSession();
  } catch {
    throw new PrivateGitSourceReadError("ADMIN_UNAUTHORIZED");
  }
  return readPinnedPrivateGitSource({
    authenticated: true,
    deploymentEnvironment: process.env.VERCEL_ENV,
    vercelProjectId: process.env.VERCEL_PROJECT_ID,
    reference: SCHNEIDER_OPERATIONAL_MODEL_PIN,
    expectedPin: SCHNEIDER_OPERATIONAL_MODEL_PIN,
    readBytes: readServerImmutableArtifactBytes,
  });
}
