import {NextResponse,type NextRequest} from 'next/server';
import {buildJ2ResearchStartRpcPlan} from
 './runfactory-j2-research-start-plan-v1';
import {J2_PILOT_RUN_ID,type J2ResearchStartDecision} from
 './runfactory-j2-research-admission-v1';

export type J2VerifiedStageStart=Readonly<{
 runStateVersion:number;stageStateVersion:number;
}>;
export type J2StartHandlerDependencies=Readonly<{
 enabled:()=>boolean;
 requireAdmin:()=>Promise<void>;
 preflight:(request:NextRequest,runId:string)=>Promise<Response>;
 execute:(plan:ReturnType<typeof buildJ2ResearchStartRpcPlan>,
  verdict:Record<string,unknown>)=>Promise<J2VerifiedStageStart>;
}>;

const headers={'Cache-Control':'private, no-store','X-Content-Type-Options':'nosniff'};
const blocked=(error:string,status=409,maybeMutated=false)=>NextResponse.json({
 ok:false,error,stageStartAuthorized:false,
 registryMayHaveBeenMutated:maybeMutated,
 checkPersistedRunBeforeAnyRetry:maybeMutated,
 environment:'SHADOW_ONLY',
},{status,headers});
function record(value:unknown):Record<string,unknown>|null{
 return value&&typeof value==='object'&&!Array.isArray(value)?
  value as Record<string,unknown>:null;
}

/** One request, one admin check, one fresh preflight, at most one canonical RPC. */
export function createJ2ResearchStartPostHandler(
 dependencies:J2StartHandlerDependencies,
){
 return async function POST(req:NextRequest){
  if(!dependencies.enabled())return blocked('SHADOW_ONLY',404);
  try{await dependencies.requireAdmin();}
  catch{return blocked('UNAUTHORIZED',401);}
  if(req.headers.get('origin')!==new URL(req.url).origin)
   return blocked('ORIGIN_MISMATCH',403);
  if(req.headers.get('content-type')?.split(';')[0]?.trim()!==
     'application/json')return blocked('REQUEST_INVALID',400);
  let body:Record<string,unknown>;
  try{
   const raw=await req.text();
   if(Buffer.byteLength(raw,'utf8')>1100||raw.length<5)
    return blocked('REQUEST_INVALID',400);
   const parsed=record(JSON.parse(raw) as unknown);
   if(!parsed)return blocked('REQUEST_INVALID',400);
   const fields=['runId','expectedRunStateVersion','contractSetSha256',
    'stageContractSha256','confirmation'];
   if(Object.keys(parsed).length!==fields.length||
      Object.keys(parsed).some(key=>!fields.includes(key)))
    return blocked('REQUEST_INVALID',400);
   body=parsed;
  }catch{return blocked('REQUEST_INVALID',400);}
  if(body.runId!==J2_PILOT_RUN_ID||
     typeof body.expectedRunStateVersion!=='number'||
     !Number.isSafeInteger(body.expectedRunStateVersion)||
     typeof body.contractSetSha256!=='string'||
     typeof body.stageContractSha256!=='string'||
     typeof body.confirmation!=='string')
   return blocked('J2_STAGE_START_REQUEST_INVALID');
  let pre:Response;
  try{pre=await dependencies.preflight(req,J2_PILOT_RUN_ID);}
  catch{return blocked('J2_STAGE_START_PREFLIGHT_UNAVAILABLE',503);}
  if(!pre.ok)return blocked('J2_STAGE_START_PREFLIGHT_BLOCKED');
  let verdict:Record<string,unknown>|null;
  try{verdict=record(await pre.json());}
  catch{return blocked('J2_STAGE_START_PREFLIGHT_INVALID',503);}
  if(!verdict||verdict.ok!==true||verdict.eligible!==true||
      verdict.stageAdmissionPreflight!=='J2_RESEARCH_START_PREFLIGHT_PASS'||
      verdict.reasonCode!=='J2_RESEARCH_START_PREFLIGHT_PASS'||
      verdict.runId!==J2_PILOT_RUN_ID||verdict.environment!=='SHADOW_ONLY'||
      verdict.readOnly!==true||verdict.stageStartAuthorized!==false||
      verdict.rpcExecuted!==false||verdict.researchExecuted!==false||
      verdict.publicationAuthorized!==false||
      verdict.expectedRunStateVersion!==body.expectedRunStateVersion||
      verdict.contractSetSha256!==body.contractSetSha256||
      verdict.stageContractSha256!==body.stageContractSha256)
   return blocked('J2_STAGE_START_PREFLIGHT_MISMATCH');
  let plan:ReturnType<typeof buildJ2ResearchStartRpcPlan>;
  try{
   plan=buildJ2ResearchStartRpcPlan(
    verdict as unknown as J2ResearchStartDecision);
  }catch{return blocked('J2_STAGE_START_PLAN_INVALID');}
  if(body.confirmation!==plan.confirmation)
   return blocked('J2_EXPLICIT_GO_REQUIRED',403);
  let result:J2VerifiedStageStart;
  try{result=await dependencies.execute(plan,verdict);}
  catch{return blocked('J2_STAGE_START_RESULT_UNVERIFIED',503,true);}
  return NextResponse.json({
   ok:true,status:'RESEARCH_STARTED',runId:J2_PILOT_RUN_ID,
   stage:'RESEARCH',stageLifecycle:'IN_PROGRESS',runStatus:'ACTIVE',
   runStateVersion:result.runStateVersion,
   stageStateVersion:result.stageStateVersion,
   contractSetSha256:verdict.contractSetSha256,
   stageContractSha256:plan.args.p_stage_contract_sha256,
   stageStartAuthorized:true,rpcExecuted:true,
   registryReadbackVerified:true,researchExecuted:false,
   artifactsPersisted:0,snapshotCreated:false,
   publicationAuthorized:false,environment:'SHADOW_ONLY',
   productionTouched:false,
  },{headers});
 };
}
