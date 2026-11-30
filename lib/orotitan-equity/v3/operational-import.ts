import { buildDynamicModel, DynamicValuationError, type DynamicModel } from "./operational-valuation-engine";
import {
  OperationalValuationInputError,
  projectOperationalReturns,
  projectOperationalValuation,
  type OperationalReturnView,
  type OperationalView,
} from "./operational-valuation-view";

export type OperationalImport = {
  returns: OperationalReturnView;
  valuation: OperationalView | null;
  dynamicModel: DynamicModel | null;
  dcfCompatibilityError: string | null;
};

/** P1.1 return eligibility is independent from the stricter Schneider DCF contract. */
export function parseOperationalImport(payload: unknown): OperationalImport {
  const returns = projectOperationalReturns(payload);
  try {
    const valuation = projectOperationalValuation(payload);
    return { returns, valuation, dynamicModel: buildDynamicModel(payload), dcfCompatibilityError: null };
  } catch (error) {
    return {
      returns,
      valuation: null,
      dynamicModel: null,
      dcfCompatibilityError: error instanceof DynamicValuationError || error instanceof OperationalValuationInputError
        ? error.code : "DCF_MODEL_INCOMPATIBLE",
    };
  }
}

/** Invalidates older asynchronous file reads as soon as a newer selection starts. */
export class LatestImportGuard {
  private generation = 0;

  begin(): number {
    this.generation += 1;
    return this.generation;
  }

  isCurrent(generation: number): boolean {
    return generation === this.generation;
  }
}
