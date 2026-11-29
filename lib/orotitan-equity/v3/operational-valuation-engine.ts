import {
  projectOperationalValuation,
  SCENARIOS,
  type ScenarioName,
} from "./operational-valuation-view";

const ACT_365_DAYS = 365;
const CORE_INTEREST = 0.04 * 0.76;
const COMBINED_INTEREST = 0.042 * 0.76;
const ACQUISITION_INTEREST = 0.043 * 0.76;
const TERMINAL_DEFAULTS: Record<ScenarioName, { growth: number; roiic: number }> = {
  BEAR: { growth: 0.02, roiic: 0.13 },
  BASE: { growth: 0.025, roiic: 0.18 },
  BULL: { growth: 0.03, roiic: 0.24 },
};

export type ForecastInput = {
  year: number;
  date: string;
  emGrowth: number;
  iaGrowth: number;
  operatingMargin: number;
  salesToCapital: number;
  importedPtcFcffB: number;
};

export type ScenarioInputs = {
  name: ScenarioName;
  forecast: ForecastInput[];
  taxRate: number;
  coreWacc: number;
  ptcWacc: number;
  terminalGrowth: number;
  terminalRoiic: number;
  stubFcffB: number;
  initialNetDebtB: number;
  externalSharesM: number;
  ptcPurchaseEvB: number;
  ptcCloseDate: string;
};

export type DynamicModel = {
  valuationDate: string;
  exitDate: string;
  referencePrice: number;
  fy26EmRevenueB: number;
  fy26IaRevenueB: number;
  fy26EbitB: number;
  dividendsPerShare: number[];
  scenarios: Record<ScenarioName, ScenarioInputs>;
};

export type ForecastResult = ForecastInput & {
  emRevenueB: number;
  iaRevenueB: number;
  revenueB: number;
  ebitB: number;
  nopatB: number;
  reinvestmentB: number;
  coreFcffB: number;
  timeYears: number;
};

export type ScenarioResult = {
  forecast: ForecastResult[];
  coreTerminalValueB: number;
  coreEnterpriseValueB: number;
  coreFairValue: number;
  ptcTerminalValueB: number;
  ptcPresentValueB: number;
  ptcPurchasePresentValueB: number;
  ptcNpvB: number;
  combinedFairValue: number;
  coreExitPrice: number;
  combinedExitPrice: number;
  coreIrr: number;
  combinedIrr: number;
  netDebtAtExit: { core: number; combined: number };
  netDebtBridge: { core: number[]; combined: number[] };
};

export type DynamicResults = Record<ScenarioName, ScenarioResult>;

export class DynamicValuationError extends Error {
  readonly code: string;

  constructor(code: string) {
    super(code);
    this.name = "DynamicValuationError";
    this.code = code;
  }
}

function fail(code: string): never {
  throw new DynamicValuationError(code);
}

function finite(value: unknown, code: string, min = -Infinity, max = Infinity): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < min || value > max) {
    return fail(code);
  }
  return value;
}

function object(value: unknown, code: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return fail(code);
  return value as Record<string, unknown>;
}

function isoDate(value: unknown, code: string): string {
  if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return fail(code);
  const date = new Date(`${value}T00:00:00Z`);
  if (!Number.isFinite(date.getTime()) || date.toISOString().slice(0, 10) !== value) return fail(code);
  return value;
}

function daysBetween(start: string, end: string): number {
  return (Date.parse(`${end}T00:00:00Z`) - Date.parse(`${start}T00:00:00Z`)) / 86_400_000;
}

function yearFraction(start: string, end: string): number {
  return daysBetween(start, end) / ACT_365_DAYS;
}

function presentValue(value: number, rate: number, years: number): number {
  return value / (1 + rate) ** years;
}

function xnpv(rate: number, flows: ReadonlyArray<readonly [string, number]>): number {
  const start = flows[0][0];
  return flows.reduce((sum, [date, amount]) => sum + presentValue(amount, rate, yearFraction(start, date)), 0);
}

/** ACT/365 XIRR solved with a bracketed bisection, so it cannot jump roots. */
export function xirrAct365(flows: ReadonlyArray<readonly [string, number]>): number {
  if (flows.length < 2 || flows.some(([date, value]) => !Number.isFinite(value) || !Number.isFinite(Date.parse(`${date}T00:00:00Z`)))) {
    return fail("CASHFLOWS_INVALID");
  }
  if (!flows.some(([, value]) => value < 0) || !flows.some(([, value]) => value > 0)) return fail("CASHFLOWS_NO_SIGN_CHANGE");
  let low = -0.999999;
  let high = 1;
  let lowValue = xnpv(low, flows);
  let highValue = xnpv(high, flows);
  while (lowValue * highValue > 0 && high < 1_000_000) {
    high = high * 2 + 1;
    highValue = xnpv(high, flows);
  }
  if (!Number.isFinite(lowValue) || !Number.isFinite(highValue) || lowValue * highValue > 0) return fail("XIRR_NO_CONVERGENCE");
  for (let iteration = 0; iteration < 160; iteration += 1) {
    const middle = (low + high) / 2;
    const value = xnpv(middle, flows);
    if (!Number.isFinite(value)) return fail("XIRR_NO_CONVERGENCE");
    if (Math.abs(value) <= 1e-13) return middle;
    if ((value > 0) === (lowValue > 0)) {
      low = middle;
      lowValue = value;
    } else {
      high = middle;
      highValue = value;
    }
  }
  const root = (low + high) / 2;
  if (Math.abs(xnpv(root, flows)) > 1e-10) return fail("XIRR_NO_CONVERGENCE");
  return root;
}

/** Builds a local, non-authoritative engine model from one imported operational JSON. */
export function buildDynamicModel(payload: unknown): DynamicModel {
  projectOperationalValuation(payload);
  const root = object(payload, "JSON_OBJECT_REQUIRED");
  const identity = object(root.identity, "IDENTITY_MISSING");
  const observations = object(root.observations, "OBSERVATIONS_MISSING");
  const assumptions = object(root.analyst_assumptions, "ASSUMPTIONS_MISSING");
  const rawScenarios = object(root.scenarios, "SCENARIOS_MISSING");
  const valuationDate = isoDate(identity.valuation_date, "VALUATION_DATE_INVALID");
  const dividendsRaw = assumptions.estimated_dividends_paid_each_may_eur;
  if (!Array.isArray(dividendsRaw) || dividendsRaw.length !== 5) return fail("DIVIDENDS_INVALID");
  const dividendsPerShare = dividendsRaw.map((value) => finite(value, "DIVIDENDS_INVALID", 0));
  const fy26EmRevenueB = finite(observations.FY2026_em_consensus_sales_b, "FY26_EM_INVALID", 0.001);
  const fy26IaRevenueB = finite(observations.FY2026_ia_consensus_sales_b, "FY26_IA_INVALID", 0.001);
  const fy26EbitB = finite(observations.FY2026_ifrs_ebit_consensus_b, "FY26_EBIT_INVALID", 0.001);
  const baseScenario = object(rawScenarios.BASE, "SCENARIO_BASE_INVALID");
  const baseReturn = object(baseScenario.core_return_detail, "RETURN_DETAIL_INVALID");
  const exitDate = isoDate(baseReturn.exit_date, "EXIT_DATE_INVALID");
  const scenarios = {} as Record<ScenarioName, ScenarioInputs>;
  for (const name of SCENARIOS) {
    const source = object(rawScenarios[name], `SCENARIO_${name}_INVALID`);
    const rows = source.forecast_fcff_b;
    if (!Array.isArray(rows) || rows.length !== 5) return fail(`FORECAST_${name}_INVALID`);
    const forecast: ForecastInput[] = [];
    let priorEm = fy26EmRevenueB;
    let priorIa = fy26IaRevenueB;
    let taxRate: number | null = null;
    let previousDate = valuationDate;
    for (const [index, rawRow] of rows.entries()) {
      const row = object(rawRow, `FORECAST_${name}_${index}_INVALID`);
      const year = finite(row.year, `FORECAST_YEAR_${name}_${index}_INVALID`, 2027, 2100);
      const date = isoDate(row.cash_flow_date, `FORECAST_DATE_${name}_${index}_INVALID`);
      if (!Number.isInteger(year) || year !== 2027 + index || Number(date.slice(0, 4)) !== year) {
        return fail(`FORECAST_YEAR_ALIGNMENT_${name}_${index}`);
      }
      if (date <= previousDate) return fail(`FORECAST_DATE_ORDER_${name}_${index}`);
      const emRevenue = finite(row.em_revenue_b, `FORECAST_EM_${name}_${index}_INVALID`, 0.001);
      const iaRevenue = finite(row.ia_revenue_b, `FORECAST_IA_${name}_${index}_INVALID`, 0.001);
      const ebit = finite(row.ifrs_ebit_b, `FORECAST_EBIT_${name}_${index}_INVALID`, 0.001);
      const nopat = finite(row.nopat_b, `FORECAST_NOPAT_${name}_${index}_INVALID`, 0.001);
      const reinvestment = finite(row.incremental_investment_b, `FORECAST_REINVESTMENT_${name}_${index}_INVALID`, 0.001);
      const margin = finite(row.ebit_margin, `FORECAST_MARGIN_${name}_${index}_INVALID`, 0, 1.5);
      const derivedTax = 1 - nopat / ebit;
      if (taxRate !== null && Math.abs(derivedTax - taxRate) > 1e-8) return fail(`TAX_INCONSISTENT_${name}`);
      taxRate = derivedTax;
      const previousRevenue = priorEm + priorIa;
      const salesToCapital = (emRevenue + iaRevenue - previousRevenue) / reinvestment;
      forecast.push({
        year,
        date,
        emGrowth: emRevenue / priorEm - 1,
        iaGrowth: iaRevenue / priorIa - 1,
        operatingMargin: margin,
        salesToCapital,
        importedPtcFcffB: finite(row.ptc_fcff_b, `FORECAST_PTC_${name}_${index}_INVALID`),
      });
      priorEm = emRevenue;
      priorIa = iaRevenue;
      previousDate = date;
    }
    const terminal = TERMINAL_DEFAULTS[name];
    const coreReturn = object(source.core_return_detail, `CORE_RETURN_DETAIL_${name}_INVALID`);
    const combinedReturn = object(source.combined_return_detail, `COMBINED_RETURN_DETAIL_${name}_INVALID`);
    if (isoDate(coreReturn.exit_date, `CORE_EXIT_DATE_${name}_INVALID`) !== exitDate ||
        isoDate(combinedReturn.exit_date, `COMBINED_EXIT_DATE_${name}_INVALID`) !== exitDate) {
      return fail(`EXIT_DATE_MISMATCH_${name}`);
    }
    scenarios[name] = {
      name,
      forecast,
      taxRate: taxRate ?? 0,
      coreWacc: finite(source.core_wacc, `CORE_WACC_${name}_INVALID`, 0.000001, 1),
      ptcWacc: finite(source.ptc_wacc, `PTC_WACC_${name}_INVALID`, 0.000001, 1),
      terminalGrowth: terminal.growth,
      terminalRoiic: terminal.roiic,
      stubFcffB: finite(source.stub_fcff_hypothesis_b, `STUB_FCFF_${name}_INVALID`),
      initialNetDebtB: finite(source.net_debt_proxy_b, `NET_DEBT_${name}_INVALID`),
      externalSharesM: finite(source.external_shares_proxy_m, `SHARES_${name}_INVALID`, 0.001),
      ptcPurchaseEvB: finite(assumptions.ptc_ev_eur_b, "PTC_PURCHASE_INVALID", 0.001),
      ptcCloseDate: isoDate(assumptions.ptc_future_close_date, "PTC_CLOSE_DATE_INVALID"),
    };
  }
  return {
    valuationDate,
    exitDate,
    referencePrice: finite(observations.market_close_eur, "REFERENCE_PRICE_INVALID", 0.001),
    fy26EmRevenueB,
    fy26IaRevenueB,
    fy26EbitB,
    dividendsPerShare,
    scenarios,
  };
}

function validateInputs(model: DynamicModel, input: ScenarioInputs): void {
  if (input.forecast.length !== 5) return fail("FORECAST_LENGTH_INVALID");
  finite(input.taxRate, "TAX_INVALID", 0, 0.75);
  finite(input.coreWacc, "CORE_WACC_INVALID", 0.000001, 1);
  finite(input.ptcWacc, "PTC_WACC_INVALID", 0.000001, 1);
  finite(input.terminalGrowth, "TERMINAL_GROWTH_INVALID", -0.05, 0.2);
  finite(input.terminalRoiic, "TERMINAL_ROIIC_INVALID", 0.000001, 2);
  if (input.coreWacc <= input.terminalGrowth || input.ptcWacc <= input.terminalGrowth) return fail("WACC_MUST_EXCEED_TERMINAL_GROWTH");
  finite(input.stubFcffB, "STUB_FCFF_INVALID");
  finite(input.initialNetDebtB, "NET_DEBT_INVALID");
  finite(input.externalSharesM, "SHARES_INVALID", 0.001);
  finite(input.ptcPurchaseEvB, "PTC_PURCHASE_INVALID", 0.001);
  isoDate(input.ptcCloseDate, "PTC_CLOSE_DATE_INVALID");
  for (const [index, row] of input.forecast.entries()) {
    finite(row.emGrowth, `EM_GROWTH_${index}_INVALID`, -0.95, 2);
    finite(row.iaGrowth, `IA_GROWTH_${index}_INVALID`, -0.95, 2);
    finite(row.operatingMargin, `OPERATING_MARGIN_${index}_INVALID`, 0, 1.5);
    finite(row.salesToCapital, `SALES_TO_CAPITAL_${index}_INVALID`, 0.000001, 1000);
    finite(row.importedPtcFcffB, `PTC_FCFF_${index}_INVALID`);
    isoDate(row.date, `FORECAST_DATE_${index}_INVALID`);
  }
  if (input.ptcCloseDate <= model.valuationDate || input.ptcCloseDate >= model.exitDate) return fail("PTC_CLOSE_DATE_OUT_OF_RANGE");
}

function forecastsFor(model: DynamicModel, input: ScenarioInputs): ForecastResult[] {
  let em = model.fy26EmRevenueB;
  let ia = model.fy26IaRevenueB;
  let previousRevenue = em + ia;
  return input.forecast.map((row) => {
    em *= 1 + row.emGrowth;
    ia *= 1 + row.iaGrowth;
    const revenueB = em + ia;
    const ebitB = revenueB * row.operatingMargin;
    const nopatB = ebitB * (1 - input.taxRate);
    const reinvestmentB = (revenueB - previousRevenue) / row.salesToCapital;
    const coreFcffB = nopatB - reinvestmentB;
    const result = {
      ...row,
      emRevenueB: em,
      iaRevenueB: ia,
      revenueB,
      ebitB,
      nopatB,
      reinvestmentB,
      coreFcffB,
      timeYears: yearFraction(model.valuationDate, row.date),
    };
    previousRevenue = revenueB;
    return result;
  });
}

function priceAtExit(terminalValue: number, lastFcff: number, exitDate: string, lastDate: string, rate: number): number {
  const lastYearStart = `${exitDate.slice(0, 4)}-01-01`;
  const fraction = yearFraction(lastYearStart, exitDate);
  const remaining = yearFraction(exitDate, lastDate);
  return presentValue(terminalValue + lastFcff * (1 - fraction), rate, remaining);
}

function debtBridge(
  model: DynamicModel,
  input: ScenarioInputs,
  forecast: ForecastResult[],
  includePtc: boolean,
): number[] {
  const dividends = model.dividendsPerShare;
  const shares = input.externalSharesM / 1000;
  let debt = input.initialNetDebtB + Math.max(input.initialNetDebtB, 0) * CORE_INTEREST * yearFraction(model.valuationDate, "2026-12-31") - input.stubFcffB;
  const exitFraction = yearFraction("2031-01-01", model.exitDate);
  const bridge = [debt];
  forecast.forEach((row, index) => {
    debt += dividends[index] * shares;
    const cashFlow = row.coreFcffB + (includePtc ? row.importedPtcFcffB : 0);
    if (index === 0 && includePtc) {
      debt += Math.max(debt, 0) * CORE_INTEREST + input.ptcPurchaseEvB + input.ptcPurchaseEvB * ACQUISITION_INTEREST * 0.25 - cashFlow;
    } else if (index === 4) {
      const interest = includePtc ? COMBINED_INTEREST : CORE_INTEREST;
      debt += Math.max(debt, 0) * interest * exitFraction - cashFlow * exitFraction;
    } else {
      const interest = includePtc ? COMBINED_INTEREST : CORE_INTEREST;
      debt += Math.max(debt, 0) * interest - cashFlow;
    }
    bridge.push(debt);
  });
  return bridge;
}

function flowsFor(model: DynamicModel, exitPrice: number, entryPrice: number): Array<readonly [string, number]> {
  return [
    [model.valuationDate, -entryPrice],
    ...model.dividendsPerShare.map((amount, index) => [`${2027 + index}-05-15`, amount] as const),
    [model.exitDate, exitPrice],
  ];
}

function priceForTarget(model: DynamicModel, exitPrice: number, target: number): number {
  const futureFlows = flowsFor(model, exitPrice, 1).slice(1);
  return futureFlows.reduce((sum, [date, amount]) => sum + presentValue(amount, target, yearFraction(model.valuationDate, date)), 0);
}

export function calculateScenario(model: DynamicModel, input: ScenarioInputs): ScenarioResult {
  validateInputs(model, input);
  const forecast = forecastsFor(model, input);
  const last = forecast[forecast.length - 1];
  const terminalNopat = last.nopatB * (1 + input.terminalGrowth);
  const coreTerminalValueB = terminalNopat * (1 - input.terminalGrowth / input.terminalRoiic) /
    (input.coreWacc - input.terminalGrowth);
  const coreEnterpriseValueB =
    presentValue(input.stubFcffB, input.coreWacc, yearFraction(model.valuationDate, "2026-12-31")) +
    forecast.reduce((sum, row) => sum + presentValue(row.coreFcffB, input.coreWacc, row.timeYears), 0) +
    presentValue(coreTerminalValueB, input.coreWacc, yearFraction(model.valuationDate, "2031-12-31"));
  const ptcTerminalValueB = last.importedPtcFcffB * (1 + input.terminalGrowth) /
    (input.ptcWacc - input.terminalGrowth);
  const ptcPresentValueB = forecast.reduce((sum, row) => sum + presentValue(row.importedPtcFcffB, input.ptcWacc, row.timeYears), 0) +
    presentValue(ptcTerminalValueB, input.ptcWacc, yearFraction(model.valuationDate, "2031-12-31"));
  const ptcPurchasePresentValueB = presentValue(input.ptcPurchaseEvB, input.ptcWacc, yearFraction(model.valuationDate, input.ptcCloseDate));
  const ptcNpvB = ptcPresentValueB - ptcPurchasePresentValueB;
  const sharesB = input.externalSharesM / 1000;
  const coreFairValue = (coreEnterpriseValueB - input.initialNetDebtB) / sharesB;
  const combinedFairValue = coreFairValue + ptcNpvB / sharesB;
  const coreBridge = debtBridge(model, input, forecast, false);
  const combinedBridge = debtBridge(model, input, forecast, true);
  const coreDebt = coreBridge[coreBridge.length - 1];
  const combinedDebt = combinedBridge[combinedBridge.length - 1];
  const lastDate = forecast[forecast.length - 1].date;
  const coreExitEnterprise = priceAtExit(coreTerminalValueB, last.coreFcffB, model.exitDate, lastDate, input.coreWacc);
  const ptcExitEnterprise = priceAtExit(ptcTerminalValueB, last.importedPtcFcffB, model.exitDate, lastDate, input.ptcWacc);
  const coreExitPrice = (coreExitEnterprise - coreDebt) / sharesB;
  const combinedExitPrice = (coreExitEnterprise + ptcExitEnterprise - combinedDebt) / sharesB;
  const coreIrr = xirrAct365(flowsFor(model, coreExitPrice, model.referencePrice));
  const combinedIrr = xirrAct365(flowsFor(model, combinedExitPrice, model.referencePrice));
  return {
    forecast,
    coreTerminalValueB,
    coreEnterpriseValueB,
    coreFairValue,
    ptcTerminalValueB,
    ptcPresentValueB,
    ptcPurchasePresentValueB,
    ptcNpvB,
    combinedFairValue,
    coreExitPrice,
    combinedExitPrice,
    coreIrr,
    combinedIrr,
    netDebtAtExit: { core: coreDebt, combined: combinedDebt },
    netDebtBridge: { core: coreBridge, combined: combinedBridge },
  };
}

export function calculateAllScenarios(model: DynamicModel): DynamicResults {
  return Object.fromEntries(SCENARIOS.map((name) => [name, calculateScenario(model, model.scenarios[name])])) as DynamicResults;
}

export function calculateAtEntryPrice(
  model: DynamicModel,
  result: ScenarioResult,
  entryPrice: number,
  includePtc: boolean,
): number {
  finite(entryPrice, "ENTRY_PRICE_INVALID", 0.001, 100_000);
  return xirrAct365(flowsFor(model, includePtc ? result.combinedExitPrice : result.coreExitPrice, entryPrice));
}

export function calculateEntryPrice(
  model: DynamicModel,
  result: ScenarioResult,
  targetYield: number,
  includePtc: boolean,
): number {
  finite(targetYield, "TARGET_YIELD_INVALID", -0.95, 5);
  return priceForTarget(model, includePtc ? result.combinedExitPrice : result.coreExitPrice, targetYield);
}

export function restoreHistoricalInputs(model: DynamicModel): DynamicModel {
  return structuredClone(model);
}
