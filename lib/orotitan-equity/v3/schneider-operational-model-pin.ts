export type PrivateGitBlobPin = Readonly<{
  repository: string;
  commit: string;
  path: string;
  blobSha: string;
  sha256: string;
  sizeBytes: number;
}>;

export const SCHNEIDER_OPERATIONAL_MODEL_PIN: PrivateGitBlobPin = Object.freeze({
  repository: "robzer13/real-orotitan",
  commit: "c4fabd69b773b400e166a5465651ef60d0c3df11",
  path: "research-workpapers/2026-10-30/OROTITAN_SCHNEIDER_OPERATIONAL_VALUATION_20261030.json",
  blobSha: "c9f06eeea714d3e528dcc80caa20bf3dff38a3b2",
  sha256: "5f0b74105cb1f081b7eb72d6b68e632e2e298061d1ce28f512b260b9d6e27de4",
  sizeBytes: 38440,
});

export function samePrivateGitBlobPin(left: unknown, right: PrivateGitBlobPin): boolean {
  if (!left || typeof left !== "object" || Array.isArray(left)) return false;
  const value = left as Record<string, unknown>;
  return value.repository === right.repository && value.commit === right.commit &&
    value.path === right.path && value.blobSha === right.blobSha &&
    value.sha256 === right.sha256 && value.sizeBytes === right.sizeBytes;
}
