select segment, count() as participants, avg(conversion) as purchase_rate,
       avg(visit) as visit_rate, avg(spend) as sales_per_customer_usd
from {{ source('retail','campaign') }}
group by segment
