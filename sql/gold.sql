create or replace table daily as
with calendar as (
    select unnest(generate_series(min(ts::date), max(ts::date), interval 1 day))::date as day
    from sales
), totals as (
    select ts::date as day, count(distinct order_id) as orders, sum(price) as gmv
    from sales group by 1
), activity as (
    select distinct ts::date as day, uid from sales
)
select c.day, coalesce(t.orders, 0) as orders, round(coalesce(t.gmv, 0), 2) as gmv,
       count(distinct uid) filter (where u.day = c.day) as dau,
       count(distinct uid) filter (where u.day >= c.day - 6) as wau,
       count(distinct uid) as mau
from calendar c
left join totals t using (day)
left join activity u on u.day between c.day - 29 and c.day
group by c.day, t.orders, t.gmv
order by c.day;

create or replace table cohorts as
with months as (
    select distinct uid, date_trunc('month', ts) as mth from sales
), tagged as (
    select *, min(mth) over (partition by uid) as cohort from months
), sizes as (
    select cohort, date_diff('month', cohort, mth) as age_months, count(*) as buyers
    from tagged group by all
)
select *, buyers / first_value(buyers) over (partition by cohort order by age_months) as retention
from sizes order by cohort, age_months;

create or replace table rfm as
with summary as (
    select uid, date_diff('day', max(ts), date '2018-09-01') as recency,
           count(distinct order_id) as frequency, round(sum(price), 2) as monetary
    from sales group by uid
)
select *, case
    when frequency >= 3 and recency <= 90 then 'loyal'
    when recency > 180 then 'dormant'
    when frequency >= 2 then 'repeat'
    else 'single'
end as segment
from summary;

create or replace table funnel as
with steps as (
    select date_trunc('month', order_purchase_timestamp::timestamp) as month,
           order_approved_at is not null as accepted,
           accepted and order_delivered_carrier_date is not null as sent,
           sent and order_status = 'delivered' as received
    from orders
    where order_purchase_timestamp < '2018-09-01'
)
select month, count(*) as placed, count(*) filter (where accepted) as approved,
       count(*) filter (where sent) as shipped, count(*) filter (where received) as delivered
from steps group by month order by month;

create or replace table monthly as
with buyers_by_month as (
    select date_trunc('month', ts) as month, uid, count(distinct order_id) as n,
           sum(price) as sales
    from sales group by month, uid
), tagged as (
    select *, min(month) over (partition by uid) as first_month from buyers_by_month
), summary as (
    select m.month, sum(m.n) as orders, count(*) as buyers, count(p.uid) as retained,
           count(*) filter (where m.first_month = m.month) as new_users, sum(m.sales) as gmv
    from tagged m
    left join tagged p on m.uid = p.uid and m.month = p.month + interval 1 month
    group by m.month
), ordering_users as (
    select date_trunc('month', order_purchase_timestamp::timestamp) as month,
           count(distinct customer_unique_id) as active_users
    from orders join customers using (customer_id)
    where order_purchase_timestamp < '2018-09-01'
    group by month
)
select s.month, orders, buyers, active_users, new_users, round(gmv, 2) as gmv,
       round(gmv / orders, 2) as aov, orders / buyers as purchase_frequency,
       buyers / active_users as conversion_rate,
       gmv / active_users as merchandise_per_ordering_user,
       gmv / buyers as merchandise_per_buyer,
       case when lag(s.month) over history = s.month - interval 1 month
            then retained / nullif(lag(buyers) over history, 0) end as retention_rate,
       1 - retention_rate as churn_rate
from summary s join ordering_users using (month)
window history as (order by s.month)
order by s.month;

create or replace table demand as
select ts::date as day, product_id, count(*) as units, avg(price) as price
from ordered_lines
where ts < timestamp '2018-09-01'
group by all;
-- Observed transaction price per SKU, not a reconstructed list price.
create or replace table price_history as
with observed as (
    select product_id, ts::date as valid_from, round(avg(price), 2) as price_brl
    from sales
    group by product_id, ts::date
), changes as (
    select * from observed
    qualify price_brl is distinct from lag(price_brl) over (
        partition by product_id order by valid_from
    )
)
select *, lead(valid_from) over (
    partition by product_id order by valid_from
) as valid_to
from changes
order by product_id, valid_from;
