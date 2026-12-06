-- BM2 and BM3 (owner decision O5, 2026-12-04).
-- BM2: a review state on the episode, set only at capture and only by a key with may_confirm.
-- BM3: forget has its own key flag, may_forget, apart from write scope.

set search_path = brain, extensions, public;

-- 1. Review state. 'unreviewed' is what every episode is unless a key with may_confirm captured it as 'confirmed'.
--    confirmed_by is an outside id (free text). confirmed_at is set by the server. external_ref is an outside pointer.
alter table episode add column if not exists review_state text not null default 'unreviewed';
alter table episode add column if not exists confirmed_by text;
alter table episode add column if not exists confirmed_at timestamptz;
alter table episode add column if not exists external_ref text;
alter table episode drop constraint if exists episode_review_state_check;
alter table episode add constraint episode_review_state_check check (
    (review_state = 'unreviewed' and confirmed_by is null and confirmed_at is null)
    or (review_state = 'confirmed' and confirmed_by is not null and confirmed_at is not null));

-- The state is set at capture and never changed. Forget and restore touch deleted_at only.
create or replace function brain.episode_review_frozen() returns trigger language plpgsql as $$
begin
    if new.review_state is distinct from old.review_state or new.confirmed_by is distinct from old.confirmed_by
       or new.confirmed_at is distinct from old.confirmed_at or new.external_ref is distinct from old.external_ref then
        raise exception 'the review state of an episode is set at capture and cannot be changed';
    end if;
    return new;
end $$;
drop trigger if exists episode_review_frozen on brain.episode;
create trigger episode_review_frozen before update on brain.episode
    for each row execute function brain.episode_review_frozen();

-- A claim carries the state of the episode it came from (copied when the claim is filed).
alter table claim add column if not exists review_state text not null default 'unreviewed'
    check (review_state in ('unreviewed', 'confirmed'));
update claim c set review_state = e.review_state from episode e where e.id = c.episode_id and e.review_state <> c.review_state;

create index if not exists episode_ns_review on episode (namespace, review_state) where review_state = 'confirmed';

-- 2. Key flags. Both off for a new key.
alter table api_client add column if not exists may_confirm boolean not null default false;
alter table api_client add column if not exists may_forget boolean not null default false;
-- Existing keys keep forget only if they are the owner's own: an admin key or a key that speaks as the user.
-- Every other existing key loses it until an admin grants it (brain.cli admin may-forget NAME).
update api_client set may_forget = true where (is_admin or speaks_as_user) and revoked_at is null;
