-- Erase must stay final (CONTRIBUTING rule 7): an erased episode keeps no outside id. confirmed_by and
-- external_ref are cleared when the text is purged. Migration 016 froze them and required confirmed_by on a
-- confirmed episode, so both rules get one narrow exception: the purge itself, and nothing else.

set search_path = brain, extensions, public;

alter table episode drop constraint if exists episode_review_state_check;
alter table episode add constraint episode_review_state_check check (
    (review_state = 'unreviewed' and confirmed_by is null and confirmed_at is null)
    or (review_state = 'confirmed' and confirmed_at is not null and (confirmed_by is not null or purged_at is not null)));

create or replace function brain.episode_review_frozen() returns trigger language plpgsql as $$
begin
    if new.review_state is distinct from old.review_state or new.confirmed_at is distinct from old.confirmed_at then
        raise exception 'the review state of an episode is set at capture and cannot be changed';
    end if;
    if new.confirmed_by is distinct from old.confirmed_by or new.external_ref is distinct from old.external_ref then
        -- only the purge may clear them: purged_at goes from null to set in the same update, and both end null
        if not (old.purged_at is null and new.purged_at is not null
                and new.confirmed_by is null and new.external_ref is null) then
            raise exception 'the review state of an episode is set at capture and cannot be changed';
        end if;
    end if;
    return new;
end $$;
