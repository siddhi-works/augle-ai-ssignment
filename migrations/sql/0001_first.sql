-- Who may see what is decided here, not only in the application.
-- The application sets app.organisation and app.sites for each transaction, from the login. Without them no row is visible.
-- Limit of this protection: whoever can run any SQL as assure_app can also set these values. So no text of a user or of a
-- language model ever becomes SQL.

create extension if not exists btree_gist;

create function current_organisation() returns uuid language sql stable
as $$ select nullif(current_setting('app.organisation', true), '')::uuid $$;

create function current_sites() returns uuid[] language sql stable
as $$ select string_to_array(nullif(current_setting('app.sites', true), ''), ',')::uuid[] $$;

create function never_changes() returns trigger language plpgsql
as $$ begin raise exception '% rows are never changed or deleted', tg_table_name using errcode = 'restrict_violation'; end $$;

-- ------------------------------------------------------------------ people and places
create table organisation (
    id uuid primary key default gen_random_uuid(),
    name text not null check (name <> ''),
    synthetic boolean not null
);

create table site (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null references organisation,
    name text not null check (name <> ''),
    timezone text not null default 'UTC',
    unique (organisation_id, id),
    unique (organisation_id, name)
);

create table member (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null references organisation,
    email text not null check (email = lower(email) and email like '%_@_%'),
    display_name text not null,
    role text not null check (role in ('inspector', 'reviewer', 'manager', 'worker')),
    password_hash text not null,
    active boolean not null default true,
    unique (email),
    unique (organisation_id, id)
);

create table member_site (
    organisation_id uuid not null,
    member_id uuid not null,
    site_id uuid not null,
    primary key (member_id, site_id),
    foreign key (organisation_id, member_id) references member (organisation_id, id),
    foreign key (organisation_id, site_id) references site (organisation_id, id)
);

-- ------------------------------------------------------------------ photos and inspections
create table media (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null,
    site_id uuid not null,
    sha256 text not null check (sha256 ~ '^[0-9a-f]{64}$'),
    mime text not null check (mime in ('image/jpeg', 'image/png')),
    width integer not null check (width between 32 and 12000),
    height integer not null check (height between 32 and 12000),
    content bytea not null check (octet_length(content) between 1 and 20000000),
    author text,
    licence text,
    source_url text,
    changes text,
    recorded_at timestamptz not null default now(),
    foreign key (organisation_id, site_id) references site (organisation_id, id),
    unique (organisation_id, site_id, id),
    unique (organisation_id, site_id, sha256)
);

-- The same photo in two inspections is two cases. The same external_key sent twice is one.
create table inspection (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null,
    site_id uuid not null,
    media_id uuid not null,
    external_key text not null check (external_key <> ''),
    captured_at timestamptz not null,
    recorded_at timestamptz not null default now(),
    foreign key (organisation_id, site_id, media_id) references media (organisation_id, site_id, id),
    unique (organisation_id, site_id, id),
    unique (organisation_id, external_key)
);

-- ------------------------------------------------------------------ models, runs, jobs
create table detector (
    sha256 text primary key check (sha256 ~ '^[0-9a-f]{64}$'),
    name text not null,
    manifest jsonb not null,
    recorded_at timestamptz not null default now()
);

create table run (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null,
    site_id uuid not null,
    inspection_id uuid not null,
    detector_sha256 text not null references detector,
    run_key text not null check (run_key ~ '^[0-9a-f]{64}$'),
    source text not null check (source in ('live', 'saved', 'synthetic')),
    requested_at timestamptz not null default now(),
    foreign key (organisation_id, site_id, inspection_id) references inspection (organisation_id, site_id, id),
    unique (organisation_id, site_id, id),
    unique (run_key)
);

-- fence grows each time a job is taken. A worker that comes back too late holds an old number and cannot write.
create table job (
    run_id uuid primary key,
    organisation_id uuid not null,
    site_id uuid not null,
    state text not null default 'waiting' check (state in ('waiting', 'taken', 'done', 'failed')),
    attempts integer not null default 0 check (attempts >= 0),
    max_attempts integer not null default 3 check (max_attempts between 1 and 10),
    fence bigint not null default 0,
    taken_by uuid,
    lease_until timestamptz,
    last_error text,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    foreign key (organisation_id, site_id, run_id) references run (organisation_id, site_id, id),
    foreign key (organisation_id, taken_by) references member (organisation_id, id),
    check ((state = 'taken') = (lease_until is not null)),
    check (state <> 'taken' or taken_by is not null),
    check (state <> 'failed' or last_error is not null)
);
create index job_open on job (created_at) where state in ('waiting', 'taken');

create table run_result (
    run_id uuid primary key,
    organisation_id uuid not null,
    site_id uuid not null,
    milliseconds integer not null check (milliseconds >= 0),
    device text not null,
    boxes integer not null check (boxes >= 0),
    finished_at timestamptz not null default now(),
    foreign key (organisation_id, site_id, run_id) references run (organisation_id, site_id, id)
);

-- What the detector saw, before any cut-off or rule.
create table observation (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null,
    site_id uuid not null,
    run_id uuid not null,
    ordinal integer not null check (ordinal >= 0),
    kind text not null check (kind in ('person', 'hard_hat', 'safety_vest', 'hivis_jacket')),
    score double precision not null check (score between 0 and 1),
    x1 double precision not null,
    y1 double precision not null,
    x2 double precision not null,
    y2 double precision not null,
    colour_ok boolean,
    check (x2 > x1 and y2 > y1),
    foreign key (organisation_id, site_id, run_id) references run (organisation_id, site_id, id),
    unique (run_id, ordinal),
    unique (organisation_id, site_id, run_id, id)
);

-- One worker of one run under one version of the worker rules, before any policy.
create table evidence (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null,
    site_id uuid not null,
    run_id uuid not null,
    rules_version text not null,
    person_id uuid not null,
    hard_hat text not null,
    safety_vest text not null,
    hivis_jacket text not null,
    hard_hat_id uuid,
    safety_vest_id uuid,
    hivis_jacket_id uuid,
    check (hard_hat in ('worn', 'not_seen', 'unclear', 'unsupported')),
    check (safety_vest in ('worn', 'not_seen', 'unclear', 'unsupported')),
    check (hivis_jacket in ('worn', 'not_seen', 'unclear', 'unsupported')),
    foreign key (organisation_id, site_id, run_id, person_id) references observation (organisation_id, site_id, run_id, id),
    foreign key (organisation_id, site_id, run_id, hard_hat_id) references observation (organisation_id, site_id, run_id, id),
    foreign key (organisation_id, site_id, run_id, safety_vest_id) references observation (organisation_id, site_id, run_id, id),
    foreign key (organisation_id, site_id, run_id, hivis_jacket_id) references observation (organisation_id, site_id, run_id, id),
    unique (run_id, rules_version, person_id),
    unique (organisation_id, site_id, id)
);

-- ------------------------------------------------------------------ policies and decisions
create table clause (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null references organisation,
    document text not null,
    document_version text not null,
    section text not null,
    page integer check (page > 0),
    body text not null check (body <> ''),
    words tsvector not null generated always as (to_tsvector('english', section || ' ' || body)) stored,
    unique (organisation_id, id),
    unique (organisation_id, document, document_version, section)
);
create index clause_words on clause using gin (words);

-- site_id empty: the rule is for all sites. A rule for one site wins over it.
create table policy_version (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null references organisation,
    site_id uuid,
    name text not null,
    version text not null,
    rule jsonb not null,
    valid_from timestamptz not null,
    valid_until timestamptz,
    clause_id uuid not null,
    approved_by uuid not null,
    approved_at timestamptz not null default now(),
    check (valid_until > valid_from),
    foreign key (organisation_id, site_id) references site (organisation_id, id),
    foreign key (organisation_id, clause_id) references clause (organisation_id, id),
    foreign key (organisation_id, approved_by) references member (organisation_id, id),
    unique (organisation_id, id),
    unique nulls not distinct (organisation_id, site_id, name, version),
    -- two versions of one rule are never valid at the same moment
    exclude using gist (
        organisation_id with =,
        coalesce(site_id, '00000000-0000-0000-0000-000000000000'::uuid) with =,
        name with =,
        tstzrange(valid_from, valid_until) with &&
    )
);

create function policy_only_ends() returns trigger language plpgsql as $$
begin
    if old.valid_until is null and new.valid_until is not null
       and to_jsonb(new) - 'valid_until' = to_jsonb(old) - 'valid_until' then
        return new;
    end if;
    raise exception 'a policy version can only be given an end, once' using errcode = 'restrict_violation';
end $$;
create trigger only_ends before update on policy_version for each row execute function policy_only_ends();
create trigger never_deleted before delete on policy_version for each row execute function never_changes();

create table decision (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null,
    site_id uuid not null,
    evidence_id uuid not null,
    policy_version_id uuid not null,
    purpose text not null check (purpose in ('applied', 'replay')),  -- replay: "what if", not what counted on that day
    code_version text not null,
    result text not null check (result in ('ok', 'violation', 'check')),
    reasons text[] not null,
    decided_at timestamptz not null default now(),
    foreign key (organisation_id, site_id, evidence_id) references evidence (organisation_id, site_id, id),
    foreign key (organisation_id, policy_version_id) references policy_version (organisation_id, id),
    unique (evidence_id, policy_version_id, purpose, code_version)
);

-- ------------------------------------------------------------------ human review
-- A correction is a new revision. blind: saved before any model result was shown.
create table review (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null,
    site_id uuid not null,
    inspection_id uuid not null,
    reviewer_id uuid not null,
    revision integer not null check (revision > 0),
    blind boolean not null,
    complete boolean not null,
    width integer not null check (width > 0),
    height integer not null check (height > 0),
    reason text,
    saved_at timestamptz not null default now(),
    check (revision = 1 or reason is not null),
    foreign key (organisation_id, site_id, inspection_id) references inspection (organisation_id, site_id, id),
    foreign key (organisation_id, reviewer_id) references member (organisation_id, id),
    unique (inspection_id, reviewer_id, revision),
    unique (organisation_id, site_id, id)
);

create table tap (
    id uuid not null,
    organisation_id uuid not null,
    site_id uuid not null,
    review_id uuid not null,
    x double precision not null check (x between 0 and 1),
    y double precision not null check (y between 0 and 1),
    unsure boolean not null default false,
    hard_hat text not null check (hard_hat in ('worn', 'not_worn', 'unclear')),
    safety_vest text not null check (safety_vest in ('worn', 'not_worn', 'unclear')),
    hivis_jacket text not null check (hivis_jacket in ('worn', 'not_worn', 'unclear')),
    primary key (review_id, id),
    foreign key (organisation_id, site_id, review_id) references review (organisation_id, site_id, id)
);

-- The proposed link between a tap and a box, kept apart from both. A person can settle an unclear one in a new row.
create table tap_match (
    id uuid primary key default gen_random_uuid(),
    organisation_id uuid not null,
    site_id uuid not null,
    review_id uuid not null,
    run_id uuid not null,
    rules_version text not null,
    method text not null,
    tap_id uuid,
    person_id uuid,
    candidates uuid[] not null default '{}',
    state text not null check (state in ('matched', 'ambiguous', 'possible_miss', 'possible_extra', 'not_claimed')),
    settled_by uuid,
    recorded_at timestamptz not null default now(),
    check (tap_id is not null or person_id is not null),
    check (settled_by is null or state <> 'ambiguous'),
    foreign key (organisation_id, site_id, review_id) references review (organisation_id, site_id, id),
    foreign key (review_id, tap_id) references tap (review_id, id),
    foreign key (organisation_id, site_id, run_id, person_id) references observation (organisation_id, site_id, run_id, id),
    foreign key (organisation_id, settled_by) references member (organisation_id, id)
);

-- ------------------------------------------------------------------ rows that never change
do $$
declare t text;
begin
    foreach t in array array['media', 'inspection', 'detector', 'run', 'run_result', 'observation', 'evidence', 'clause',
                             'decision', 'review', 'tap', 'tap_match'] loop
        execute format('create trigger never_changes before update or delete on %I for each row execute function never_changes()', t);
    end loop;
end $$;

-- ------------------------------------------------------------------ access
do $$
declare t text;
begin
    foreach t in array array['media', 'inspection', 'run', 'job', 'run_result', 'observation', 'evidence', 'decision', 'review', 'tap', 'tap_match'] loop
        execute format('alter table %I enable row level security', t);
        execute format('create policy own_sites on %I using (organisation_id = current_organisation() and site_id = any (current_sites()))', t);
    end loop;
    foreach t in array array['member', 'member_site', 'clause'] loop
        execute format('alter table %I enable row level security', t);
        execute format('create policy own_organisation on %I using (organisation_id = current_organisation())', t);
    end loop;
end $$;

alter table organisation enable row level security;
create policy own on organisation using (id = current_organisation());
alter table site enable row level security;
create policy own_sites on site using (organisation_id = current_organisation() and id = any (current_sites()));
alter table policy_version enable row level security;
create policy own_sites on policy_version
    using (organisation_id = current_organisation() and (site_id is null or site_id = any (current_sites())));

-- The one door before a login: it gives back only the row of this address.
create function find_login(address text)
returns table (member_id uuid, organisation_id uuid, role text, password_hash text, sites uuid[])
language sql stable security definer set search_path = pg_catalog, public, pg_temp
as $$
    select m.id, m.organisation_id, m.role, m.password_hash,
           coalesce(array_agg(s.site_id) filter (where s.site_id is not null), '{}')
    from public.member m left join public.member_site s on s.member_id = m.id
    where m.email = lower(address) and m.active
    group by m.id
$$;
revoke all on function find_login(text) from public;
grant execute on function find_login(text) to assure_app;

grant usage on schema public to assure_app;
grant select on alembic_version to assure_app;
grant select on organisation, site, member_site, media, inspection, detector, run, job, run_result, observation, evidence,
                clause, policy_version, decision, review, tap, tap_match to assure_app;
grant select (id, organisation_id, display_name, role, active) on member to assure_app;
grant insert on media, inspection, run, job, run_result, observation, evidence, policy_version, decision, review, tap, tap_match
    to assure_app;
grant update (state, attempts, fence, taken_by, lease_until, last_error, updated_at) on job to assure_app;
grant update (valid_until) on policy_version to assure_app;
