import {NextRequest} from 'next/server';
import {requireAdminSession} from '@/lib/auth/admin-session';
import {isHostedJ2ResearchStageStartEnabled} from
 '@/lib/orotitan-equity/product/hosted-shadow-research-gate';
import {getJ2ResearchStageStartShadowClient} from
 '@/lib/orotitan-equity/product/runfactory-j2-stage-start-shadow-server';
import {GET as verifiedResearchPreflight} from
 '@/app/admin/research-factory/j2-research/preflight/route';
import {J2_PILOT_RUN_ID} from
 '@/lib/orotitan-equity/product/runfactory-j2-research-admission-v1';
import {createJ2ResearchStartPostHandler,type J2StartHandlerDependencies} from
 '@/lib/orotitan-equity/product/runfactory-j2-stage-start-handler';

export const runtime='nodejs';
export const dynamic='force-dynamic';
export const maxDuration=60;

function object(value:unknown):Record<string,unknown>{
 if(!value||typeof value!=='object'||Array.isArray(value))
  throw Error('J2_STAGE_START_INVALID_RECORD');
 return value as Record<string,unknown>;
}
function rows(value:unknown,max:number):Record<string,unknown>[]{
 if(!Array.isArray(value)||value.length>max)
  throw Error('J2_STAGE_START_INVALID_READBACK');
 return (value as unknown[]).map(object);
}
function string(value:unknown):string{
 if(typeof value!=='string'||!value)throw Error('J2_STAGE_START_INVALID_FIELD');
 return value;
}

const dependencies:J2StartHandlerDependencies={
 enabled:()=>isHostedJ2ResearchStageStartEnabled(process.env),
 requireAdmin:requireAdminSession,
 preflight:async(req,runId)=>{
  const target=new URL(req.url);
  target.pathname='/admin/research-factory/j2-research/preflight';
  target.search='?runId='+encodeURIComponent(runId);
  // Each mutation attempt gets a separate authenticated, read-only Registry proof.
  return verifiedResearchPreflight(new NextRequest(target,{
   method:'GET',headers:{cookie:req.headers.get('cookie')??''},
  }));
 },
 execute:async(plan,verdict)=>{
  if(verdict.runId!==J2_PILOT_RUN_ID)
   throw Error('J2_STAGE_START_RUN_MISMATCH');
  const client=getJ2ResearchStageStartShadowClient();
  // Exactly one POST; transport and caller never retry an uncertain result.
  const rpc=await client.rpc(plan.rpc,plan.args).retry(false);
  if(rpc.error)throw Error('J2_STAGE_START_RPC_FAILED');
  const reply=object(rpc.data);
  if(reply.run_id!==J2_PILOT_RUN_ID||reply.stage!=='RESEARCH'||
     reply.idempotent_replay!==false||reply.stage_revision!==1||
     reply.stage_state_version!==1)
   throw Error('J2_STAGE_START_RPC_RESULT_UNVERIFIED');
  const runContext=object(verdict.runContext);
  const [runQ,stageQ,eventsQ,snapshotQ]=await Promise.all([
   client.from('orotitan_runs').select(
    'run_id,issuer_id,security_id,dossier_id,run_status,run_type,current_stage,state_version,contract_set_sha256,data_cutoff,baseline_snapshot_id,published_at'
   ).eq('run_id',J2_PILOT_RUN_ID).single(),
   client.from('orotitan_run_stages').select(
    'run_id,stage_code,stage_contract_name,stage_contract_version,stage_contract_sha256,lifecycle_status,stage_revision,state_version,handoff_gate_name,handoff_gate_state,active_manifest_artifact_id,active_manifest_version,active_manifest_kind,started_at'
   ).eq('run_id',J2_PILOT_RUN_ID).eq('stage_code','RESEARCH').single(),
   client.from('orotitan_run_events').select(
    'run_id,stage_code,event_type,idempotency_key,request_fingerprint_sha256'
   ).eq('run_id',J2_PILOT_RUN_ID).eq('event_type','STAGE_STARTED').limit(2),
   client.from('research_snapshots').select('snapshot_id')
    .eq('dossier_id',string(runContext.dossierId)).limit(1),
  ]);
  if(runQ.error||stageQ.error||eventsQ.error||snapshotQ.error)
   throw Error('J2_STAGE_START_POSTCOMMIT_READ_FAILED');
  const run=object(runQ.data),stage=object(stageQ.data),
   events=rows(eventsQ.data,2),snapshots=rows(snapshotQ.data,1);
  if(run.run_id!==J2_PILOT_RUN_ID||
     run.issuer_id!==runContext.issuerId||
     run.security_id!==runContext.securityId||
     run.dossier_id!==runContext.dossierId||
     run.data_cutoff!==runContext.dataCutoff||
     run.contract_set_sha256!==verdict.contractSetSha256||
     run.run_status!=='ACTIVE'||run.run_type!=='INITIAL'||
     run.current_stage!=='RESEARCH'||
     run.state_version!==Number(verdict.expectedRunStateVersion)+1||
     run.baseline_snapshot_id!==null||run.published_at!==null||
     stage.run_id!==J2_PILOT_RUN_ID||stage.stage_code!=='RESEARCH'||
     stage.stage_contract_name!==plan.args.p_stage_contract_name||
     stage.stage_contract_version!==plan.args.p_stage_contract_version||
     stage.stage_contract_sha256!==plan.args.p_stage_contract_sha256||
     stage.lifecycle_status!=='IN_PROGRESS'||stage.stage_revision!==1||
     stage.state_version!==1||stage.handoff_gate_name!=='READY_FOR_DEEP_DIVE'||
     stage.handoff_gate_state!=='NOT_EVALUATED'||
     stage.active_manifest_artifact_id!==null||
     stage.active_manifest_version!==null||stage.active_manifest_kind!==null||
     typeof stage.started_at!=='string'||!stage.started_at||
     events.length!==1||events[0].run_id!==J2_PILOT_RUN_ID||
     events[0].stage_code!=='RESEARCH'||
     events[0].idempotency_key!==plan.args.p_idempotency_key||
     events[0].request_fingerprint_sha256!==
      plan.args.p_request_fingerprint_sha256||snapshots.length!==0)
   throw Error('J2_STAGE_START_POSTCOMMIT_MISMATCH');
  return {runStateVersion:Number(run.state_version),
   stageStateVersion:Number(stage.state_version)};
 },
};

export const POST=createJ2ResearchStartPostHandler(dependencies);
