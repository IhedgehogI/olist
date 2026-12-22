select *
from {{ ref('commerce') }}
where dau > wau or wau > mau or gmv < 0 or orders < 0
