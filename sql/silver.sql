-- One row per purchased item. Joining payments or reviews here would multiply sales.
create or replace table ordered_lines as
select order_id, order_item_id, customer_unique_id as uid, customer_state as state,
       product_id, seller_id, coalesce(product_category_name, 'unknown') as category,
       order_purchase_timestamp::timestamp as ts, price, freight_value
from orders
join customers using (customer_id)
join order_items using (order_id)
join products using (product_id);

-- Retrospective GMV uses settled orders only.
create or replace table sales as
select l.*, o.order_delivered_customer_date::timestamp as delivered
from ordered_lines l
join orders o using (order_id)
where o.order_status = 'delivered' and l.ts < timestamp '2018-09-01';

-- Historical model inputs keep cancellations and never use the final delivery status.
create or replace table attempts as
select uid, order_id, ts, state, sum(price) as amount, count(*) as units
from ordered_lines
group by uid, order_id, ts, state;
