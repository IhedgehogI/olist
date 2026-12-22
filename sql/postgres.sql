create table if not exists events (
    event_id uuid primary key, payload jsonb not null,
    received_at timestamptz default now() not null,
    check (payload->>'event_id'=event_id::text)
);
create index if not exists events_received on events(received_at);
create table if not exists product_state(
 product_id text not null, valid_from timestamptz not null, stock int not null check(stock>=0),
 price numeric(14,2) not null check(price>0), primary key(product_id,valid_from));
-- SCD2 keeps late corrections in chronological order, [from, to).
create or replace view product_scd2 as
select *,lead(valid_from,1,'infinity'::timestamptz) over(partition by product_id order by valid_from) valid_to
from product_state;
