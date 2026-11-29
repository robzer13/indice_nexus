import test from "node:test";
import assert from "node:assert/strict";
import {
  cashflowsAtPurchasePrice,
  entryPriceForTargetReturn,
  marginOfSafety,
  OperationalReturnInputError,
  xirrAct365,
  xirrAtPurchasePrice,
  type DatedCashflow,
} from "../lib/orotitan-equity/v3/operational-return-engine";

const syntheticFlows:DatedCashflow[]=[
  {date:"2025-01-01",amount:-100},
  {date:"2026-01-01",amount:110},
];

test("XIRR solves synthetic ACT/365 flows to the expected annual return",()=>{
  assert.ok(Math.abs(xirrAct365(syntheticFlows)-.1)<1e-12);
  assert.ok(Math.abs(xirrAtPurchasePrice(syntheticFlows,100)-.1)<1e-12);
  assert.ok(Math.abs(xirrAtPurchasePrice(syntheticFlows,200)+.45)<1e-12);
});

test("XIRR uses actual elapsed days over 365, including leap days",()=>{
  const flows=[{date:"2024-01-01",amount:-100},{date:"2025-01-01",amount:110}];
  const expected=Math.pow(1.1,365/366)-1;
  assert.ok(Math.abs(xirrAct365(flows)-expected)<1e-12);
});

test("target entry price discounts each dated cashflow to the valuation date",()=>{
  assert.ok(Math.abs(entryPriceForTargetReturn(syntheticFlows,.1)-100)<1e-10);
  assert.ok(entryPriceForTargetReturn(syntheticFlows,.15)<entryPriceForTargetReturn(syntheticFlows,.1));
});

test("return decreases monotonically as the hypothetical purchase price rises",()=>{
  const low=xirrAtPurchasePrice(syntheticFlows,80);
  const middle=xirrAtPurchasePrice(syntheticFlows,100);
  const high=xirrAtPurchasePrice(syntheticFlows,150);
  assert.ok(low>middle&&middle>high);
});

test("higher target return strictly lowers the discounted entry price",()=>{
  const prices=[0,.1,.125,.15,.2].map(rate=>entryPriceForTargetReturn(syntheticFlows,rate));
  for(let index=1;index<prices.length;index++)assert.ok(prices[index]<prices[index-1]);
});

test("invalid prices, targets, dates and cashflow sequences are rejected",()=>{
  for(const price of [0,-1,NaN,Infinity]){
    assert.throws(()=>cashflowsAtPurchasePrice(syntheticFlows,price),{code:"PURCHASE_PRICE_INVALID"});
  }
  for(const target of [-1,-Infinity,NaN,Infinity]){
    assert.throws(()=>entryPriceForTargetReturn(syntheticFlows,target),{code:"TARGET_RETURN_INVALID"});
  }
  const invalid=[
    [] as DatedCashflow[],
    [{date:"2025-01-01",amount:100},{date:"2026-01-01",amount:-110}],
    [{date:"2025-01-01",amount:-100},{date:"2026-01-01",amount:0}],
    [{date:"2025-01-01",amount:-100},{date:"2025-01-01",amount:110}],
    [{date:"2025-02-30",amount:-100},{date:"2026-01-01",amount:110}],
  ];
  for(const flows of invalid)assert.throws(()=>xirrAct365(flows),OperationalReturnInputError);
});

test("solver converges for negative and high synthetic returns",()=>{
  assert.ok(Math.abs(xirrAct365([{date:"2025-01-01",amount:-100},{date:"2026-01-01",amount:90}])+.1)<1e-12);
  assert.ok(Math.abs(xirrAct365([{date:"2025-01-01",amount:-100},{date:"2026-01-01",amount:900}])-8)<1e-11);
});

test("margin of safety is measured against fair value, independently of upside",()=>{
  assert.ok(Math.abs((marginOfSafety(125,100)??0)-.2)<1e-12);
  assert.ok(Math.abs((marginOfSafety(80,100)??0)+.25)<1e-12);
  assert.equal(marginOfSafety(0,100),null);
  assert.equal(marginOfSafety(100,0),null);
});
