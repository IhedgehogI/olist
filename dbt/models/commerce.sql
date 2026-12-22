select day, orders, gmv, dau, wau, mau, gmv/nullIf(orders,0) as aov,
       dau/nullIf(mau,0) as stickiness
from {{ source('retail','daily') }}
