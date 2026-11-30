import {readFileSync} from "node:fs";
import test from "node:test";
import assert from "node:assert/strict";
import {
  buildDynamicModel,
  calculateAllScenarios,
  calculateAtEntryPrice,
  calculateEntryPrice,
  calculateScenario,
  DynamicValuationError,
  parseDecimalInput,
  restoreHistoricalInputs,
  xirrAct365,
} from "../lib/orotitan-equity/v3/operational-valuation-engine";
import {SCENARIOS,OperationalValuationInputError} from "../lib/orotitan-equity/v3/operational-valuation-view";
import {entryPriceForTargetReturn,xirrAtPurchasePrice} from "../lib/orotitan-equity/v3/operational-return-engine";
import {LatestImportGuard,parseOperationalImport,QUALIFIED_SCHNEIDER_DCF_SHA256,sha256Hex} from "../lib/orotitan-equity/v3/operational-import";

const modelFixture=()=>{
  const rates={BEAR:[.04,.03,.025],BASE:[.09,.06,.2],BULL:[.13,.08,.25]} as const;
  const scenario=(name:keyof typeof rates)=>{
    let em=100;let ia=60;let priorRevenue=160;
    const forecast=Array.from({length:5},(_,index)=>{
      em*=1+rates[name][0];ia*=1+rates[name][1];
      const revenue=em+ia;const margin=rates[name][2]+index*.002;
      const ebit=revenue*margin;const nopat=ebit*.76;
      const reinvestment=(revenue-priorRevenue)/1.8;const fcff=nopat-reinvestment;
      const row={year:2027+index,cash_flow_date:`${2027+index}-12-31`,em_revenue_b:em,
        ia_revenue_b:ia,revenue_b:revenue,ebit_margin:margin,ifrs_ebit_b:ebit,nopat_b:nopat,
        incremental_investment_b:reinvestment,fcff_b:fcff,implied_roiic:nopat/reinvestment,
        time_exponent:index+1,ptc_fcff_b:1+index*.1};
      priorRevenue=revenue;
      return row;
    });
    const coreFlows=[['2026-10-30',-70] as const,...[2027,2028,2029,2030,2031].map(year=>[`${year}-05-15`,2] as const),['2031-10-30',100] as const];
    const combinedFlows=[...coreFlows.slice(0,-1),['2031-10-30',110] as const];
    const coreIrr=xirrAct365(coreFlows);const combinedIrr=xirrAct365(combinedFlows);
    return {
      stub_fcff_hypothesis_b:5,core_wacc:name==="BEAR"?.09:name==="BASE"?.08:.072,
      ptc_wacc:name==="BEAR"?.1:name==="BASE"?.085:.075,net_debt_proxy_b:15,
      external_shares_proxy_m:1000,core_fair_value_eur:100,combined_fair_value_eur:101,
      ptc_acquisition_npv_b:1,ptc_fair_value_adjustment_eur:1,core_irr:coreIrr,combined_irr:combinedIrr,
      core_terminal_pv_fraction_of_ev:.7,price_ladder_combined:{"0.1":80,"0.125":75,"0.15":70},
      core_return_detail:{exit_date:"2031-10-30",xirr_5y:coreIrr,cashflows:coreFlows},
      combined_return_detail:{exit_date:"2031-10-30",xirr_5y:combinedIrr,cashflows:combinedFlows},forecast_fcff_b:forecast,
    };
  };
  return {
    identity:{type:"NON_AUTHORITATIVE_OPERATIONAL_ANALYST_MODEL",run_id:"00000000-0000-4000-8000-000000000001",
      data_cutoff:"2026-10-30",valuation_date:"2026-10-30",calculation_date:"2026-11-19",
      valuation_lock:"NOT_CREATED",registry_write:false,valuation_admission_under_v31:"NO"},
    observations:{market_close_eur:70,FY2026_em_consensus_sales_b:100,FY2026_ia_consensus_sales_b:60,
      FY2026_ifrs_ebit_consensus_b:25},
    analyst_assumptions:{economic_external_shares_proxy_m:1000,illustrative_oct_net_debt_b:15,
      ptc_ev_eur_b:20,ptc_future_close_date:"2027-09-30",estimated_dividends_paid_each_may_eur:[2,2,2,2,2]},
    scenarios:{BEAR:scenario("BEAR"),BASE:scenario("BASE"),BULL:scenario("BULL")},
  };
};
const throwsCode=(run:()=>unknown,code:string)=>assert.throws(run,(error:unknown)=>
  error instanceof DynamicValuationError&&error.code===code);

test("reconstructs five years of core FCFF from annual segment assumptions",()=>{
  const model=buildDynamicModel(modelFixture());
  const result=calculateAllScenarios(model).BASE;
  assert.equal(result.forecast.length,5);
  for(const row of result.forecast){
    assert.ok(Math.abs(row.coreFcffB-(row.nopatB-row.reinvestmentB))<1e-12);
    assert.ok(Math.abs(row.revenueB-row.emRevenueB-row.iaRevenueB)<1e-12);
  }
  assert.equal(result.forecast[0].date,"2027-12-31");
});

test("reproduces ACT/365 XIRR and converges numerically",()=>{
  const result=xirrAct365([["2020-01-01",-100],["2021-01-01",110]]);
  assert.ok(Math.abs(result-(1.1**(365/366)-1))<1e-12);
  assert.ok(Number.isFinite(result));
});

test("decimal input accepts comma or dot and rejects incomplete or ambiguous values",()=>{
  assert.equal(parseDecimalInput(" 12,375 "),12.375);
  assert.equal(parseDecimalInput("12.375"),12.375);
  for(const invalid of [""," ","12,","12.","1,234.5","1.234,5","abc","Infinity"])
    assert.ok(Number.isNaN(parseDecimalInput(invalid)),invalid);
});

test("rejects invalid inputs and requires WACC above terminal growth",()=>{
  const model=buildDynamicModel(modelFixture());
  const invalid={...model.scenarios.BASE,coreWacc:model.scenarios.BASE.coreTerminalGrowth};
  throwsCode(()=>calculateScenario(model,invalid),"CORE_WACC_MUST_EXCEED_TERMINAL_GROWTH");
  const invalidPtc={...model.scenarios.BASE,ptcWacc:model.scenarios.BASE.ptcTerminalGrowth};
  throwsCode(()=>calculateScenario(model,invalidPtc),"PTC_WACC_MUST_EXCEED_TERMINAL_GROWTH");
  const noReinvestment={...model.scenarios.BASE,forecast:model.scenarios.BASE.forecast.map((row,i)=>
    i===0?{...row,salesToCapital:0}:row)};
  throwsCode(()=>calculateScenario(model,noReinvestment),"SALES_TO_CAPITAL_0_INVALID");
  const result=calculateAllScenarios(model).BASE;
  throwsCode(()=>calculateAtEntryPrice(model,result,0,true),"ENTRY_PRICE_INVALID");
  throwsCode(()=>calculateEntryPrice(model,result,Number.NaN,true),"TARGET_YIELD_INVALID");
  throwsCode(()=>xirrAct365([["2020-01-01",-100],["2020-01-01",50]]),"CASHFLOW_DATES_NOT_STRICTLY_INCREASING");
  throwsCode(()=>xirrAct365([["2020-01-01",-100],["2021-01-01",200],["2022-01-01",-150],["2023-01-01",100]]),"CASHFLOW_SIGNS_INVALID");
});

test("intrinsic value responds to operating and discount assumptions, not entry price",()=>{
  const model=buildDynamicModel(modelFixture());
  const baseline=calculateAllScenarios(model).BASE;
  const softerMargin={...model.scenarios.BASE,forecast:model.scenarios.BASE.forecast.map(row=>
    ({...row,operatingMargin:row.operatingMargin-.02}))};
  const higherTax={...model.scenarios.BASE,taxRate:model.scenarios.BASE.taxRate+.05};
  const lowerSalesToCapital={...model.scenarios.BASE,forecast:model.scenarios.BASE.forecast.map(row=>
    ({...row,salesToCapital:row.salesToCapital-.3}))};
  const lowerTerminalRoiic={...model.scenarios.BASE,terminalRoiic:model.scenarios.BASE.terminalRoiic-.04};
  const lowerWacc={...model.scenarios.BASE,coreWacc:.07};
  const higherGrowth={...model.scenarios.BASE,coreTerminalGrowth:.03};
  assert.ok(calculateScenario(model,softerMargin).coreFairValue<baseline.coreFairValue);
  assert.ok(calculateScenario(model,higherTax).coreFairValue<baseline.coreFairValue);
  assert.ok(calculateScenario(model,lowerSalesToCapital).coreFairValue<baseline.coreFairValue);
  assert.ok(calculateScenario(model,lowerTerminalRoiic).coreFairValue<baseline.coreFairValue);
  assert.ok(calculateScenario(model,lowerWacc).coreFairValue>baseline.coreFairValue);
  assert.ok(calculateScenario(model,higherGrowth).coreFairValue>baseline.coreFairValue);
  const modelWithNewReference={...model,referencePrice:20};
  assert.equal(calculateAllScenarios(modelWithNewReference).BASE.coreFairValue,baseline.coreFairValue);
});

test("core and PTC terminal growths affect only their own valuation components",()=>{
  const model=buildDynamicModel(modelFixture());
  const baseline=calculateScenario(model,model.scenarios.BASE);
  const changedCore=calculateScenario(model,{...model.scenarios.BASE,coreTerminalGrowth:.03});
  assert.notEqual(changedCore.coreFairValue,baseline.coreFairValue);
  assert.equal(changedCore.ptcNpvB,baseline.ptcNpvB);
  const changedPtc=calculateScenario(model,{...model.scenarios.BASE,ptcTerminalGrowth:.03});
  assert.equal(changedPtc.coreFairValue,baseline.coreFairValue);
  assert.notEqual(changedPtc.ptcNpvB,baseline.ptcNpvB);
  assert.equal(model.ptcCloseDate,"2027-09-30");
  assert.equal("ptcCloseDate" in model.scenarios.BASE,false);
});

test("higher purchase price lowers XIRR and higher target yield lowers entry price",()=>{
  const model=buildDynamicModel(modelFixture());
  const result=calculateAllScenarios(model).BASE;
  const cheap=calculateAtEntryPrice(model,result,60,true);
  const dear=calculateAtEntryPrice(model,result,80,true);
  assert.ok(cheap>dear);
  assert.ok(calculateEntryPrice(model,result,.15,true)<calculateEntryPrice(model,result,.1,true));
});

test("PTC calculations use imported FCFF and reset restores cloned historical assumptions",()=>{
  const model=buildDynamicModel(modelFixture());
  const result=calculateAllScenarios(model).BASE;
  const revisedPtc={...model.scenarios.BASE,ptcWacc:.095};
  const revised=calculateScenario(model,revisedPtc);
  assert.notEqual(revised.ptcNpvB,result.ptcNpvB);
  assert.deepEqual(result.forecast.map(row=>row.importedPtcFcffB),[1,1.1,1.2,1.3,1.4]);
  const restored=restoreHistoricalInputs(model);
  restored.scenarios.BASE.forecast[0].emGrowth+=.1;
  assert.notEqual(restored.scenarios.BASE.forecast[0].emGrowth,model.scenarios.BASE.forecast[0].emGrowth);
  assert.deepEqual(SCENARIOS,["BEAR","BASE","BULL"]);
});

test("the feature branch has Vercel automatic deployments disabled",()=>{
  const config=JSON.parse(readFileSync(new URL("../vercel.json",import.meta.url),"utf8"));
  assert.equal(config.git?.deploymentEnabled?.["feat/orotitan-p12-p13-dynamic-valuation"],false);
});

test("PTC close date is displayed as locked and cannot be edited in the cockpit",()=>{
  const client=readFileSync(new URL("../app/admin/orotitan/valuation/operational-valuation-client.tsx",import.meta.url),"utf8");
  assert.match(client,/Date de clôture · verrouillée<input type="date" disabled value=\{model\.ptcCloseDate\}/);
  assert.doesNotMatch(client,/updateParameter\("ptcCloseDate"/);
});

test("compatible import exposes both P1.1 returns and the Schneider DCF",()=>{
  const imported=parseOperationalImport(modelFixture(),QUALIFIED_SCHNEIDER_DCF_SHA256);
  assert.ok(imported.dynamicModel);
  assert.equal(imported.dcfCompatibilityError,null);
  const flows=imported.returns.scenarios.BASE.coreCashflows;
  assert.ok(Number.isFinite(xirrAtPurchasePrice(flows,200)));
  assert.ok(entryPriceForTargetReturn(flows,.125)>0);
});

test("P1.1-valid import keeps the return simulator when DCF conventions are incompatible",()=>{
  const payload=modelFixture();
  delete (payload.analyst_assumptions as Record<string,unknown>).economic_external_shares_proxy_m;
  const imported=parseOperationalImport(payload,QUALIFIED_SCHNEIDER_DCF_SHA256);
  assert.ok(imported.returns);
  assert.equal(imported.valuation,null);
  assert.equal(imported.dynamicModel,null);
  assert.equal(imported.dcfCompatibilityError,"SHARES_INVALID");
  const flows=imported.returns.scenarios.BASE.combinedCashflows;
  assert.ok(Number.isFinite(xirrAtPurchasePrice(flows,200)));
  assert.ok(entryPriceForTargetReturn(flows,.125)>0);
});

test("invalid P1.1 imports are rejected instead of falling back to stale results",()=>{
  assert.throws(()=>parseOperationalImport({},"0".repeat(64)),OperationalValuationInputError);
  const payload=modelFixture();
  payload.identity.valuation_lock="CREATED";
  assert.throws(()=>parseOperationalImport(payload,"0".repeat(64)),/AUTHORITY_CONFLICT/);
});

test("the configured qualified SHA-256 admits DCF",()=>{
  const original=parseOperationalImport(modelFixture(),QUALIFIED_SCHNEIDER_DCF_SHA256);
  assert.ok(original.dynamicModel);
});

test("modified file bytes fail DCF admission but keep valid P1.1 flows",async()=>{
  const modifiedPayload=modelFixture();
  modifiedPayload.observations.FY2026_em_consensus_sales_b+=.1;
  const modifiedBytes=new TextEncoder().encode(JSON.stringify(modifiedPayload));
  const modifiedSha=await sha256Hex(modifiedBytes.buffer as ArrayBuffer);
  assert.notEqual(modifiedSha,QUALIFIED_SCHNEIDER_DCF_SHA256);
  const imported=parseOperationalImport(modifiedPayload,modifiedSha);
  assert.equal(imported.dynamicModel,null);
  assert.equal(imported.valuation,null);
  assert.equal(imported.dcfCompatibilityError,"DCF_SOURCE_HASH_UNQUALIFIED");
  assert.ok(Number.isFinite(xirrAtPurchasePrice(imported.returns.scenarios.BASE.coreCashflows,200)));
});

test("SHA-256 is computed from the exact byte buffer",async()=>{
  const bytes=new TextEncoder().encode("abc");
  assert.equal(await sha256Hex(bytes.buffer as ArrayBuffer),"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
});

test("successive file selections ignore stale reads and replace prior mode state",async()=>{
  const guard=new LatestImportGuard();
  const visible:{current:{filename:string;result:ReturnType<typeof parseOperationalImport>}|null}={current:null};
  let resolveFirst!:(payload:unknown)=>void;
  const firstPayload=new Promise<unknown>(resolve=>{resolveFirst=resolve;});
  const load=(filename:string,payload:Promise<unknown>,sourceSha256:string)=>{
    const ticket=guard.begin();
    visible.current=null;
    return payload.then(value=>{
      if(!guard.isCurrent(ticket))return;
      visible.current={filename,result:parseOperationalImport(value,sourceSha256)};
    });
  };
  const first=load("compatible.json",firstPayload,QUALIFIED_SCHNEIDER_DCF_SHA256);
  const incompatible=modelFixture();
  incompatible.scenarios.BASE.forecast_fcff_b=[];
  await load("returns-only.json",Promise.resolve(incompatible),"0".repeat(64));
  assert.equal(visible.current?.filename,"returns-only.json");
  assert.equal(visible.current?.result.dynamicModel,null);
  resolveFirst(modelFixture());
  await first;
  assert.equal(visible.current?.filename,"returns-only.json");
  assert.equal(visible.current?.result.dynamicModel,null);
});
