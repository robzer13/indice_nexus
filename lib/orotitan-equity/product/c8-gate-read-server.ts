import 'server-only';
import {getC8ShadowServiceClient} from './c8-shadow-service-client';

/** Only C8 readback traffic can leave this client, including a GET-only read RPC. */
export function getC8GateReadClient() {
  return getC8ShadowServiceClient();
}
