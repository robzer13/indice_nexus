import {GET as readVerifiedJ1Handoff} from
 '@/app/admin/research-factory/run-preflight/handoff/route';
import {getJ2ResearchStageStartShadowClient} from
 '@/lib/orotitan-equity/product/runfactory-j2-stage-start-shadow-server';
import {isHostedJ2ResearchPreviewEnabled} from
 '@/lib/orotitan-equity/product/hosted-shadow-research-gate';
import {createJ2ResearchPreflightGetHandler} from
 '@/lib/orotitan-equity/product/runfactory-j2-research-preflight-handler';

export const runtime='nodejs';
export const dynamic='force-dynamic';

export const GET=createJ2ResearchPreflightGetHandler({
 enabled:()=>isHostedJ2ResearchPreviewEnabled(process.env),
 readVerifiedHandoff:readVerifiedJ1Handoff,
 getClient:getJ2ResearchStageStartShadowClient,
});
