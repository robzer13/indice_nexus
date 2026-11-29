export type DatedCashflow = {date:string;amount:number};

export class OperationalReturnInputError extends Error {
  readonly code:string;
  constructor(code:string){super(code);this.code=code;this.name="OperationalReturnInputError";}
}

function fail(code:string):never{throw new OperationalReturnInputError(code);}

function utcDay(value:string):number {
  if(!/^\d{4}-\d{2}-\d{2}$/.test(value))return fail("CASHFLOW_DATE_INVALID");
  const date=new Date(`${value}T00:00:00.000Z`);
  if(!Number.isFinite(date.getTime())||date.toISOString().slice(0,10)!==value)return fail("CASHFLOW_DATE_INVALID");
  return date.getTime();
}

/** The model's single initial investment followed by dated positive shareholder flows. */
export function validateShareholderCashflows(
  cashflows:readonly DatedCashflow[],
  valuationDate?:string,
):DatedCashflow[] {
  if(!Array.isArray(cashflows)||cashflows.length<2)return fail("CASHFLOWS_REQUIRED");
  if(cashflows.length>500)return fail("CASHFLOWS_LIMIT_EXCEEDED");
  let previousDay=-Infinity;
  const clean=cashflows.map((flow,index)=>{
    if(!flow||typeof flow!=="object")return fail("CASHFLOW_INVALID");
    if(typeof flow.date!=="string")return fail("CASHFLOW_DATE_INVALID");
    const day=utcDay(flow.date);
    if(day<=previousDay)return fail("CASHFLOW_DATES_NOT_STRICTLY_INCREASING");
    previousDay=day;
    if(!Number.isFinite(flow.amount)||flow.amount===0)return fail("CASHFLOW_AMOUNT_INVALID");
    if(index===0?flow.amount>=0:flow.amount<=0)return fail("CASHFLOW_SIGNS_INVALID");
    return {date:flow.date,amount:flow.amount};
  });
  if(valuationDate!==undefined&&clean[0].date!==valuationDate)return fail("CASHFLOW_START_DATE_MISMATCH");
  return clean;
}

function npvAtRate(cashflows:readonly DatedCashflow[],rate:number):number {
  const firstDay=utcDay(cashflows[0].date);
  const logBase=Math.log1p(rate);
  let total=0;
  for(const flow of cashflows){
    const years=(utcDay(flow.date)-firstDay)/(365*24*60*60*1000);
    total+=flow.amount*Math.exp(-years*logBase);
  }
  return total;
}

/** Solve an XIRR using ACT/365 fixed and a bounded bisection root finder. */
export function xirrAct365(cashflowsInput:readonly DatedCashflow[]):number {
  const cashflows=validateShareholderCashflows(cashflowsInput);
  const atZero=npvAtRate(cashflows,0);
  if(Math.abs(atZero)<1e-14)return 0;

  let low=-0.999999999999;
  let high=0;
  let lowValue=npvAtRate(cashflows,low);
  let highValue=atZero;
  if(!(lowValue>0)||!(highValue<0)){
    if(highValue>0){
      high=0.1;
      highValue=npvAtRate(cashflows,high);
      while(highValue>0&&high<1e8){
        high=high*2+0.1;
        highValue=npvAtRate(cashflows,high);
      }
    }
  }
  if(!(lowValue>=0)||!(highValue<=0))return fail("XIRR_NO_CONVERGENCE");
  if(highValue===0)return high;

  for(let iteration=0;iteration<256;iteration++){
    const mid=low+(high-low)/2;
    const value=npvAtRate(cashflows,mid);
    if(!Number.isFinite(value)&&value!==Infinity&&value!==-Infinity)return fail("XIRR_NO_CONVERGENCE");
    if(value>0){low=mid;lowValue=value;}else{high=mid;highValue=value;}
    if(high-low<=1e-12*Math.max(1,Math.abs(mid)))return low+(high-low)/2;
  }
  return fail("XIRR_NO_CONVERGENCE");
}

export function cashflowsAtPurchasePrice(
  cashflowsInput:readonly DatedCashflow[],
  purchasePrice:number,
):DatedCashflow[] {
  if(!Number.isFinite(purchasePrice)||purchasePrice<=0)return fail("PURCHASE_PRICE_INVALID");
  const cashflows=validateShareholderCashflows(cashflowsInput);
  return [{...cashflows[0],amount:-purchasePrice},...cashflows.slice(1)];
}

export function xirrAtPurchasePrice(
  cashflows:readonly DatedCashflow[],
  purchasePrice:number,
):number {
  return xirrAct365(cashflowsAtPurchasePrice(cashflows,purchasePrice));
}

/** Discount all dated positive shareholder cashflows to the original valuation date. */
export function entryPriceForTargetReturn(
  cashflowsInput:readonly DatedCashflow[],
  targetReturn:number,
):number {
  if(!Number.isFinite(targetReturn)||targetReturn<=-1)return fail("TARGET_RETURN_INVALID");
  const cashflows=validateShareholderCashflows(cashflowsInput);
  const firstDay=utcDay(cashflows[0].date);
  const logBase=Math.log1p(targetReturn);
  const price=cashflows.slice(1).reduce((sum,flow)=>{
    const years=(utcDay(flow.date)-firstDay)/(365*24*60*60*1000);
    return sum+flow.amount*Math.exp(-years*logBase);
  },0);
  if(!Number.isFinite(price)||price<=0)return fail("ENTRY_PRICE_NO_CONVERGENCE");
  return price;
}

export function marginOfSafety(fairValue:number,purchasePrice:number):number|null {
  if(!Number.isFinite(fairValue)||!Number.isFinite(purchasePrice)||fairValue<=0||purchasePrice<=0)return null;
  return 1-purchasePrice/fairValue;
}
