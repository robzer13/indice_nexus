-- J2 qualification against the frozen Registry RPC using synthetic local rows.
-- psql variable j2_pins is supplied by the PostgreSQL 17 disposable runner.
\set ON_ERROR_STOP on
\o /dev/null
select set_config('j2.contract_pins', :'j2_pins', false);
\o
do $$
declare
  pins jsonb := current_setting('j2.contract_pins')::jsonb;
  issuer uuid; security uuid; dossier uuid;
  started_run uuid; stale_run uuid; rollback_run uuid; concurrent_run uuid;
  created jsonb; started jsonb; replay jsonb;
  research jsonb;
  n integer;
begin
  select count(*) into n from jsonb_object_keys(pins);
  if n <> 15 then raise exception 'J2_EXPECTED_15_PINS'; end if;
  if public.orotitan_contract_set_sha256(pins) <>
     '3644e501909326af04d66730fa30b1ac3da0d82fb6b717202af6d948f3211fe2' then
    raise exception 'J2_CONTRACT_SET_SHA_MISMATCH';
  end if;
  research := pins->'research_stage';
  if research->>'version' <> '2.0' or research->>'content_sha256' <>
     'cdd62f087ff8f8dc97f0c16586d634001f2cef1c44f9e4540e087778cdaa7a01' then
    raise exception 'J2_RESEARCH_PIN_MISMATCH';
  end if;
  select issuer_id,security_id,dossier_id into issuer,security,dossier
  from public.legacy_company_identity_map order by legacy_company_id limit 1;
  if issuer is null or security is null or dossier is null then
    raise exception 'J2_SYNTHETIC_IDENTITY_FIXTURE_MISSING';
  end if;

  created := public.create_orotitan_run('j2:443:create',issuer,
    'IMPOSED_COMPANY','ANALYZE','INITIAL',date '2026-10-30',null,null,
    '3.1','3.1',pins,'3644e501909326af04d66730fa30b1ac3da0d82fb6b717202af6d948f3211fe2',repeat('b',64));
  started_run := (created->>'run_id')::uuid;
  perform public.bind_orotitan_run_identity(started_run,1,security,dossier,
    null,null,'j2:443:bind',repeat('c',64));
  if not exists(select 1 from public.orotitan_runs where run_id=started_run
      and run_status='CREATED' and state_version=2 and current_stage is null) then
    raise exception 'J2_INITIAL_RUN_READBACK_FAILED';
  end if;

  started := public.start_orotitan_stage(started_run,'RESEARCH',2,
    research->>'name',research->>'version',research->>'content_sha256',
    'orotitan:j2:research:start:v1:'||started_run::text,repeat('a',64),'PILOTAGE');
  if started->>'idempotent_replay' <> 'false' or
     started->>'stage' <> 'RESEARCH' or started->>'stage_state_version' <> '1' then
    raise exception 'J2_FIRST_CALL_NOT_NEW';
  end if;
  replay := public.start_orotitan_stage(started_run,'RESEARCH',2,
    research->>'name',research->>'version',research->>'content_sha256',
    'orotitan:j2:research:start:v1:'||started_run::text,repeat('a',64),'PILOTAGE');
  if replay->>'idempotent_replay' <> 'true' then
    raise exception 'J2_REPLAY_NOT_IDEMPOTENT';
  end if;
  select count(*) into n from public.orotitan_run_stages where run_id=started_run
    and stage_code='RESEARCH' and lifecycle_status='IN_PROGRESS'
    and stage_revision=1 and state_version=1
    and handoff_gate_name='READY_FOR_DEEP_DIVE'
    and handoff_gate_state='NOT_EVALUATED';
  if n <> 1 then raise exception 'J2_STAGE_READBACK_INVALID'; end if;
  select count(*) into n from public.orotitan_run_events where run_id=started_run
    and event_type='STAGE_STARTED' and stage_code='RESEARCH'
    and idempotency_key='orotitan:j2:research:start:v1:'||started_run::text
    and request_fingerprint_sha256=repeat('a',64);
  if n <> 1 then raise exception 'J2_EVENT_READBACK_INVALID'; end if;
  if not exists(select 1 from public.orotitan_runs where run_id=started_run
      and run_status='ACTIVE' and current_stage='RESEARCH' and state_version=3
      and baseline_snapshot_id is null and published_at is null) then
    raise exception 'J2_FINAL_RUN_READBACK_INVALID';
  end if;
  if exists(select 1 from public.research_snapshots where dossier_id=dossier) then
    raise exception 'J2_UNEXPECTED_SNAPSHOT';
  end if;

  created := public.create_orotitan_run('j2:444:create',issuer,
    'IMPOSED_COMPANY','ANALYZE','INITIAL',date '2026-10-29',null,null,
    '3.1','3.1',pins,'3644e501909326af04d66730fa30b1ac3da0d82fb6b717202af6d948f3211fe2',repeat('d',64));
  stale_run := (created->>'run_id')::uuid;
  perform public.bind_orotitan_run_identity(stale_run,1,security,dossier,
    null,null,'j2:444:bind',repeat('e',64));
  begin
    perform public.start_orotitan_stage(stale_run,'RESEARCH',1,
      research->>'name',research->>'version',research->>'content_sha256',
      'j2:444:stale',repeat('f',64),'PILOTAGE');
    raise exception 'J2_STALE_CAS_ACCEPTED';
  exception when serialization_failure then null; end;
  begin
    perform public.start_orotitan_stage(stale_run,'RESEARCH',2,
      research->>'name',research->>'version',repeat('0',64),
      'j2:444:bad-pin',repeat('1',64),'PILOTAGE');
    raise exception 'J2_BAD_PIN_ACCEPTED';
  exception when check_violation then null; end;
  if not exists(select 1 from public.orotitan_runs where run_id=stale_run
      and run_status='CREATED' and current_stage is null and state_version=2) or
     exists(select 1 from public.orotitan_run_stages where run_id=stale_run) or
     exists(select 1 from public.orotitan_run_events where run_id=stale_run
       and event_type='STAGE_STARTED') then
    raise exception 'J2_STALE_CAS_PARTIAL_EFFECT';
  end if;

  created := public.create_orotitan_run('j2:445:create',issuer,
    'IMPOSED_COMPANY','ANALYZE','INITIAL',date '2026-10-28',null,null,
    '3.1','3.1',pins,'3644e501909326af04d66730fa30b1ac3da0d82fb6b717202af6d948f3211fe2',repeat('2',64));
  rollback_run := (created->>'run_id')::uuid;
  perform public.bind_orotitan_run_identity(rollback_run,1,security,dossier,
    null,null,'j2:445:bind',repeat('3',64));
  create or replace function public.orotitan_j2_test_abort_event()
  returns trigger language plpgsql as $trigger$
  begin
    if current_setting('orotitan.j2_abort_run',true)=new.run_id::text
       and new.event_type='STAGE_STARTED' then
      raise exception 'J2_TEST_ABORT_BEFORE_EVENT' using errcode='P7001';
    end if;
    return new;
  end
  $trigger$;
  create trigger orotitan_j2_test_abort_event
    before insert on public.orotitan_run_events
    for each row execute function public.orotitan_j2_test_abort_event();
  perform set_config('orotitan.j2_abort_run',rollback_run::text,true);
  begin
    perform public.start_orotitan_stage(rollback_run,'RESEARCH',2,
      research->>'name',research->>'version',research->>'content_sha256',
      'j2:445:abort',repeat('4',64),'PILOTAGE');
    raise exception 'J2_TEST_ABORT_NOT_RAISED';
  exception when sqlstate 'P7001' then null; end;
  drop trigger orotitan_j2_test_abort_event on public.orotitan_run_events;
  drop function public.orotitan_j2_test_abort_event();
  if not exists(select 1 from public.orotitan_runs where run_id=rollback_run
      and run_status='CREATED' and current_stage is null and state_version=2) or
     exists(select 1 from public.orotitan_run_stages where run_id=rollback_run) or
     exists(select 1 from public.orotitan_run_events where run_id=rollback_run
       and event_type='STAGE_STARTED') or
     exists(select 1 from public.research_snapshots where dossier_id=dossier) then
    raise exception 'J2_FAILED_TRANSACTION_LEFT_PARTIAL_EFFECT';
  end if;

  created := public.create_orotitan_run('j2:446:create',issuer,
    'IMPOSED_COMPANY','ANALYZE','INITIAL',date '2026-10-27',null,null,
    '3.1','3.1',pins,'3644e501909326af04d66730fa30b1ac3da0d82fb6b717202af6d948f3211fe2',repeat('5',64));
  concurrent_run := (created->>'run_id')::uuid;
  perform public.bind_orotitan_run_identity(concurrent_run,1,security,dossier,
    null,null,'j2:446:bind',repeat('6',64));
  raise notice 'J2_LOCAL_POSTGRES_READY concurrent_run_id=%',concurrent_run;
end $$;

select r.run_id,r.run_status,r.current_stage,r.state_version,
       s.stage_code,s.lifecycle_status,s.stage_revision,s.state_version stage_state_version,
       e.event_type,e.idempotency_key,e.request_fingerprint_sha256
from public.orotitan_runs r
join public.orotitan_run_stages s using(run_id)
join public.orotitan_run_events e using(run_id)
where r.creation_idempotency_key='j2:443:create'
  and s.stage_code='RESEARCH' and e.event_type='STAGE_STARTED';
