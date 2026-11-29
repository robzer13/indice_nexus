import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import {
  TrustedLoaderError,
  verifyRegisteredArtifactBytes,
  type ArtifactRow,
} from "../lib/orotitan-equity/v3/pilotage-trusted-loader-v3-1";

const repository = "synthetic/private-research";
const commit = "d".repeat(40);

function digest(bytes: Uint8Array, algorithm: "sha1" | "sha256"): string {
  if (algorithm === "sha256") return createHash(algorithm).update(bytes).digest("hex");
  return createHash(algorithm).update(Buffer.from(`blob ${bytes.length}\0`)).update(bytes).digest("hex");
}

function fixture(label: "ASM historical URI" | "Adyen commit URI", historical: boolean) {
  const bytes = Buffer.from(`synthetic integrity fixture: ${label}`, "utf8");
  const path = `runs/synthetic/${label === "ASM historical URI" ? "asm" : "adyen"}/valuation.json`;
  const row: ArtifactRow = {
    artifact_id: "77777777-7777-4777-8777-777777777777", version: 2,
    run_id: "88888888-8888-4888-8888-888888888888", stage_code: "DEEP_DIVE",
    artifact_type: "VALUATION_ARTIFACT", authority_class: "AUTHORITATIVE_STAGE_OUTPUT",
    authority_state: "AUTHORITATIVE", artifact_status: "SEALED", availability_state: "AVAILABLE",
    media_type: "application/json", size_bytes: bytes.byteLength, hash_algorithm: "SHA-256",
    content_sha256: digest(bytes, "sha256"), storage_backend: "PRIVATE_GITHUB",
    storage_uri: historical ? `github://${repository}/${path}` : `github://${repository}@${commit}/${path}`,
    github_repository: repository, github_path: path, github_commit_sha: commit,
    github_blob_sha: digest(bytes, "sha1"), manifest_artifact_id: null, manifest_version: null,
  };
  return { row, bytes };
}

function expectCode(action: () => unknown, code: string): void {
  assert.throws(action, error => error instanceof TrustedLoaderError && error.code === code);
}

test("Registry byte proof accepts historical ASM and commit-pinned Adyen URI forms", () => {
  const asm = fixture("ASM historical URI", true);
  const adyen = fixture("Adyen commit URI", false);

  assert.equal(verifyRegisteredArtifactBytes(asm.row, asm.bytes).bytesVerified, true);
  assert.equal(verifyRegisteredArtifactBytes(adyen.row, adyen.bytes).bytesVerified, true);
});

test("Registry byte proof rejects inconsistent historical and immutable URIs", () => {
  const { row, bytes } = fixture("ASM historical URI", true);
  for (const storageUri of [
    `github://other/repo/${row.github_path}`,
    `github://${repository}/other/path.json`,
    `github://${repository}@${"e".repeat(40)}/${row.github_path}`,
    `github://${repository}@${commit}/${row.github_path}?ref=main`,
  ]) {
    expectCode(() => verifyRegisteredArtifactBytes({ ...row, storage_uri: storageUri }, bytes), "IMMUTABLE_URI_MISMATCH");
  }
});

test("Registry byte proof retains distinct size, SHA-256, and Git blob integrity failures", () => {
  const { row, bytes } = fixture("Adyen commit URI", false);
  expectCode(() => verifyRegisteredArtifactBytes({ ...row, size_bytes: row.size_bytes + 1 }, bytes), "ARTIFACT_SIZE_MISMATCH");

  const altered = Buffer.from(bytes);
  altered[0] ^= 1;
  expectCode(() => verifyRegisteredArtifactBytes(row, altered), "ARTIFACT_SHA256_MISMATCH");
  expectCode(() => verifyRegisteredArtifactBytes({ ...row, github_blob_sha: "a".repeat(40) }, bytes), "ARTIFACT_GIT_BLOB_SHA_MISMATCH");
});
