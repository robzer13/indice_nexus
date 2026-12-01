import 'server-only';
import {createJ2ResearchStageStartShadowClient} from
 './runfactory-j2-stage-start-shadow-transport';

/** No client request may supply a backend or credential. This client is only
 * mounted on the isolated J2 SHADOW Preview. */
export function getJ2ResearchStageStartShadowClient(){
 return createJ2ResearchStageStartShadowClient(fetch,process.env);
}
