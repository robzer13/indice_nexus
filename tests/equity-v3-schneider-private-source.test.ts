import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { SCREENER_PRODUCTION_VERCEL_PROJECT_ID } from "../lib/orotitan-equity/v3/valuation-artifact-catalog-v1";
import { LatestImportGuard } from "../lib/orotitan-equity/v3/operational-import";
import { privateSourceResponse } from "../lib/orotitan-equity/v3/private-source-response";
import {
  readPinnedPrivateGitSource,
  PrivateGitSourceReadError,
  type PrivateGitSourceReader,
} from "../lib/orotitan-equity/v3/schneider-operational-model-source";
import { SCHNEIDER_OPERATIONAL_MODEL_PIN, samePrivateGitBlobPin, type PrivateGitBlobPin } from "../lib/orotitan-equity/v3/schneider-operational-model-pin";
import { fetchSchneiderOperationalImport, SchneiderOperationalSourceError } from "../lib/orotitan-equity/v3/schneider-operational-model-client";

function syntheticPin(bytes: Uint8Array): PrivateGitBlobPin {
  const header = Buffer.from(`blob ${bytes.byteLength}\0`, "utf8");
  return {
    repository: "robzer13/real-orotitan",
    commit: "c4fabd69b773b400e166a5465651ef60d0c3df11",
    path: "research-workpapers/test-only/synthetic-source.json",
    blobSha: createHash("sha1").update(header).update(bytes).digest("hex"),
    sha256: createHash("sha256").update(bytes).digest("hex"),
    sizeBytes: bytes.byteLength,
  };
}

function readOptions(input: {
  authenticated?: boolean;
  deploymentEnvironment?: string;
  vercelProjectId?: string;
  reference?: PrivateGitBlobPin;
  expectedPin?: PrivateGitBlobPin;
  readBytes?: PrivateGitSourceReader;
}) {
  return {
    authenticated: input.authenticated ?? true,
    deploymentEnvironment: input.deploymentEnvironment ?? "production",
    vercelProjectId: input.vercelProjectId ?? SCREENER_PRODUCTION_VERCEL_PROJECT_ID,
    reference: input.reference!,
    expectedPin: input.expectedPin!,
    readBytes: input.readBytes!,
  };
}

test("Schneider reference is pinned to the qualified private commit and bytes", () => {
  assert.deepEqual(SCHNEIDER_OPERATIONAL_MODEL_PIN, {
    repository: "robzer13/real-orotitan",
    commit: "c4fabd69b773b400e166a5465651ef60d0c3df11",
    path: "research-workpapers/2026-10-30/OROTITAN_SCHNEIDER_OPERATIONAL_VALUATION_20261030.json",
    blobSha: "c9f06eeea714d3e528dcc80caa20bf3dff38a3b2",
    sha256: "5f0b74105cb1f081b7eb72d6b68e632e2e298061d1ce28f512b260b9d6e27de4",
    sizeBytes: 38440,
  });
  assert.equal(samePrivateGitBlobPin(SCHNEIDER_OPERATIONAL_MODEL_PIN, SCHNEIDER_OPERATIONAL_MODEL_PIN), true);
  assert.equal(samePrivateGitBlobPin({ ...SCHNEIDER_OPERATIONAL_MODEL_PIN, commit: "a".repeat(40) }, SCHNEIDER_OPERATIONAL_MODEL_PIN), false);
});

test("private source read requires admin and the Production project before GitHub access", async () => {
  const bytes = new TextEncoder().encode("synthetic test bytes; no financial data");
  const pin = syntheticPin(bytes);
  let reads = 0;
  const readBytes: PrivateGitSourceReader = async () => { reads += 1; return bytes; };

  await assert.rejects(readPinnedPrivateGitSource(readOptions({
    authenticated: false, reference: pin, expectedPin: pin, readBytes,
  })), (error: unknown) => error instanceof PrivateGitSourceReadError && error.code === "ADMIN_UNAUTHORIZED");
  await assert.rejects(readPinnedPrivateGitSource(readOptions({
    deploymentEnvironment: "preview", reference: pin, expectedPin: pin, readBytes,
  })), (error: unknown) => error instanceof PrivateGitSourceReadError && error.code === "ENVIRONMENT_NOT_AUTHORIZED");
  await assert.rejects(readPinnedPrivateGitSource(readOptions({
    vercelProjectId: "prj-shadow", reference: pin, expectedPin: pin, readBytes,
  })), (error: unknown) => error instanceof PrivateGitSourceReadError && error.code === "ENVIRONMENT_NOT_AUTHORIZED");
  assert.equal(reads, 0);
});

test("private source rejects changed repository, path, or commit before reading", async () => {
  const bytes = new TextEncoder().encode("synthetic test bytes; no financial data");
  const pin = syntheticPin(bytes);
  let reads = 0;
  const readBytes: PrivateGitSourceReader = async () => { reads += 1; return bytes; };
  for (const invalid of [
    { ...pin, repository: "robzer13/indice_nexus" },
    { ...pin, commit: "a".repeat(40) },
    { ...pin, path: "../../arbitrary.json" },
  ]) {
    await assert.rejects(readPinnedPrivateGitSource(readOptions({
      reference: invalid, expectedPin: pin, readBytes,
    })), (error: unknown) => error instanceof PrivateGitSourceReadError && error.code === "IMMUTABLE_REFERENCE_NOT_ALLOWLISTED");
  }
  assert.equal(reads, 0);
});

test("private source preserves exact bytes and checks GitHub failures and altered bytes", async () => {
  const bytes = new TextEncoder().encode("synthetic test bytes; no financial data");
  const pin = syntheticPin(bytes);
  let received: unknown;
  const loaded = await readPinnedPrivateGitSource(readOptions({
    reference: pin, expectedPin: pin,
    readBytes: async ref => { received = ref; return bytes; },
  }));
  assert.equal(loaded, bytes);
  assert.deepEqual(received, {
    storage_backend: "PRIVATE_GITHUB",
    github_repository: pin.repository,
    github_path: pin.path,
    github_commit_sha: pin.commit,
  });

  await assert.rejects(readPinnedPrivateGitSource(readOptions({
    reference: pin, expectedPin: pin,
    readBytes: async () => { throw new Error("provider details are private"); },
  })), (error: unknown) => error instanceof PrivateGitSourceReadError && error.code === "IMMUTABLE_SOURCE_UNAVAILABLE");
  const changed = bytes.slice(); changed[0] ^= 1;
  await assert.rejects(readPinnedPrivateGitSource(readOptions({
    reference: pin, expectedPin: pin, readBytes: async () => changed,
  })), (error: unknown) => error instanceof PrivateGitSourceReadError && error.code === "ARTIFACT_SHA256_MISMATCH");
  await assert.rejects(readPinnedPrivateGitSource(readOptions({
    reference: pin, expectedPin: pin, readBytes: async () => bytes.slice(1),
  })), (error: unknown) => error instanceof PrivateGitSourceReadError && error.code === "ARTIFACT_SIZE_MISMATCH");
  const incorrectBlobPin = { ...pin, blobSha: "0".repeat(40) };
  await assert.rejects(readPinnedPrivateGitSource(readOptions({
    reference: incorrectBlobPin, expectedPin: incorrectBlobPin, readBytes: async () => bytes,
  })), (error: unknown) => error instanceof PrivateGitSourceReadError && error.code === "ARTIFACT_GIT_BLOB_SHA_MISMATCH");
});

test("private source response authenticates before reading and never caches bytes", async () => {
  const bytes = new Uint8Array([0, 123, 34, 120, 34, 58, 49, 125, 255]);
  let loaded = 0;
  const unauthorized = await privateSourceResponse({
    isAuthenticated: async () => false,
    loadBytes: async () => { loaded += 1; return bytes; },
  });
  assert.equal(unauthorized.status, 401);
  assert.equal(unauthorized.headers.get("cache-control"), "private, no-store, no-cache, max-age=0, must-revalidate");
  assert.equal(loaded, 0);

  const response = await privateSourceResponse({
    isAuthenticated: async () => true,
    loadBytes: async () => { loaded += 1; return bytes; },
  });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("cache-control"), "private, no-store, no-cache, max-age=0, must-revalidate");
  assert.deepEqual(new Uint8Array(await response.arrayBuffer()), bytes);
  assert.equal(loaded, 1);

  const unavailable = await privateSourceResponse({
    isAuthenticated: async () => true,
    loadBytes: async () => { throw new Error("private GitHub details"); },
  });
  assert.equal(unavailable.status, 503);
  assert.equal(await unavailable.text(), JSON.stringify({ error: "PRIVATE_SOURCE_UNAVAILABLE" }));
});

test("late Schneider responses are discarded after successive company selections", async () => {
  const guard = new LatestImportGuard();
  const firstSchneiderGeneration = guard.begin();
  let release!: (response: Response) => void;
  const delayed = new Promise<Response>(resolve => { release = resolve; });
  const firstRequest = fetchSchneiderOperationalImport(
    () => guard.isCurrent(firstSchneiderGeneration), undefined, async () => delayed);

  guard.begin(); // ASM or Adyen selection invalidates the first request.
  const secondSchneiderGeneration = guard.begin();
  const secondRequest = fetchSchneiderOperationalImport(
    () => guard.isCurrent(secondSchneiderGeneration), undefined,
    async () => new Response("", { status: 503 }));
  release(new Response("late response", { status: 200 }));

  assert.equal(await firstRequest, null);
  await assert.rejects(secondRequest, (error: unknown) => error instanceof SchneiderOperationalSourceError &&
    error.code === "SCHNEIDER_SOURCE_UNAVAILABLE");

  const bodyGuard = new LatestImportGuard();
  const bodyGeneration = bodyGuard.begin();
  let releaseBody!: (body: ArrayBuffer) => void;
  const lateBody = new Promise<ArrayBuffer>(resolve => { releaseBody = resolve; });
  const bodyRequest = fetchSchneiderOperationalImport(
    () => bodyGuard.isCurrent(bodyGeneration), undefined,
    async () => ({ ok: true, status: 200, arrayBuffer: () => lateBody } as Response));
  bodyGuard.begin(); // A selection change while the response body is still streaming.
  releaseBody(new Uint8Array([1, 2, 3]).buffer);
  assert.equal(await bodyRequest, null);
});

test("Schneider client maps authentication and integrity failures without parsing results", async () => {
  const current = () => true;
  await assert.rejects(fetchSchneiderOperationalImport(current, undefined,
    async () => new Response("private body is suppressed", { status: 401 })),
  (error: unknown) => error instanceof SchneiderOperationalSourceError && error.code === "SCHNEIDER_SOURCE_UNAUTHORIZED");
  await assert.rejects(fetchSchneiderOperationalImport(current, undefined,
    async () => new Response("bad", { status: 200 })),
  (error: unknown) => error instanceof SchneiderOperationalSourceError && error.code === "SCHNEIDER_SOURCE_SIZE_MISMATCH");
});
