import { isProductionRegistryReadAllowed } from "./valuation-artifact-catalog-v1";
import {
  verifyImmutableArtifactContentBytes,
  type ImmutableArtifactByteExpectation,
} from "./pilotage-trusted-loader-v3-1";
import type { ImmutableGithubArtifactReference } from "./pilotage-trusted-loader-server";
import { samePrivateGitBlobPin, type PrivateGitBlobPin } from "./schneider-operational-model-pin";

export type PrivateGitSourceReadErrorCode =
  | "ADMIN_UNAUTHORIZED"
  | "ENVIRONMENT_NOT_AUTHORIZED"
  | "IMMUTABLE_REFERENCE_NOT_ALLOWLISTED"
  | "IMMUTABLE_SOURCE_UNAVAILABLE"
  | "ARTIFACT_HASH_FORMAT_INVALID"
  | "ARTIFACT_EXCEEDS_MAX_BYTES"
  | "ARTIFACT_SIZE_MISMATCH"
  | "ARTIFACT_SHA256_MISMATCH"
  | "ARTIFACT_GIT_BLOB_SHA_MISMATCH";

export class PrivateGitSourceReadError extends Error {
  constructor(readonly code: PrivateGitSourceReadErrorCode) {
    super(code);
    this.name = "PrivateGitSourceReadError";
  }
}

export type PrivateGitSourceReader = (reference: ImmutableGithubArtifactReference) => Promise<Uint8Array>;

/** Resolves an explicitly pinned private source after auth and Production isolation checks. */
export async function readPinnedPrivateGitSource(input: {
  authenticated: boolean;
  deploymentEnvironment: string | undefined;
  vercelProjectId: string | undefined;
  reference: PrivateGitBlobPin;
  expectedPin: PrivateGitBlobPin;
  readBytes: PrivateGitSourceReader;
}): Promise<Uint8Array> {
  if (!input.authenticated) throw new PrivateGitSourceReadError("ADMIN_UNAUTHORIZED");
  if (!isProductionRegistryReadAllowed(input.deploymentEnvironment, input.vercelProjectId)) {
    throw new PrivateGitSourceReadError("ENVIRONMENT_NOT_AUTHORIZED");
  }
  if (!samePrivateGitBlobPin(input.reference, input.expectedPin)) {
    throw new PrivateGitSourceReadError("IMMUTABLE_REFERENCE_NOT_ALLOWLISTED");
  }

  const reference: ImmutableGithubArtifactReference = {
    storage_backend: "PRIVATE_GITHUB",
    github_repository: input.expectedPin.repository,
    github_path: input.expectedPin.path,
    github_commit_sha: input.expectedPin.commit,
  };
  let bytes: Uint8Array;
  try {
    bytes = await input.readBytes(reference);
  } catch {
    throw new PrivateGitSourceReadError("IMMUTABLE_SOURCE_UNAVAILABLE");
  }

  const expectation: ImmutableArtifactByteExpectation = {
    sizeBytes: input.expectedPin.sizeBytes,
    sha256: input.expectedPin.sha256,
    gitBlobSha: input.expectedPin.blobSha,
  };
  try {
    verifyImmutableArtifactContentBytes(bytes, expectation);
  } catch (error) {
    const integrityCodes: PrivateGitSourceReadErrorCode[] = [
      "ARTIFACT_HASH_FORMAT_INVALID",
      "ARTIFACT_EXCEEDS_MAX_BYTES",
      "ARTIFACT_SIZE_MISMATCH",
      "ARTIFACT_SHA256_MISMATCH",
      "ARTIFACT_GIT_BLOB_SHA_MISMATCH",
    ];
    if (error instanceof Error && integrityCodes.includes(error.message as PrivateGitSourceReadErrorCode)) {
      throw new PrivateGitSourceReadError(error.message as PrivateGitSourceReadErrorCode);
    }
    throw new PrivateGitSourceReadError("IMMUTABLE_SOURCE_UNAVAILABLE");
  }
  return bytes;
}
