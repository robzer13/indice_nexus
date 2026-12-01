\set ON_ERROR_STOP on
SET ROLE service_role;
SELECT public.orotitan_j1_c8_accept_solo_review_v1(
 'orotitan:c8:decision:j1-concurrent-local', :'review_id'::uuid,
 :'review_sha', 'ACCEPTER J1 SHADOW EN MODE SOLO',
 'GO_ACCEPT_J1_SOLO_LOCAL_20261201', 'SUPABASE_AUTH',
 '11111111-1111-4111-8111-111111111111'::uuid,
 'https://github.com/robzer13/indice_nexus/blob/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/docs/audits/J1_LOCAL_MATRIX.md',
 'b7b5a42a341118bd12e64c086640ec9f5ffd7082476dbb6152136cab519e462e');
RESET ROLE;
