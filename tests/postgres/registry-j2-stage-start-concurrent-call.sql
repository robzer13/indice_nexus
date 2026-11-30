\set ON_ERROR_STOP on
select set_config('orotitan.j2_delay_run', :'run_id', false);
select public.start_orotitan_stage(
  :'run_id'::uuid,'RESEARCH',2,:'stage_name',:'stage_version',:'stage_sha',
  'orotitan:j2:research:start:v1:'||:'run_id',repeat('7',64),'PILOTAGE'
);
