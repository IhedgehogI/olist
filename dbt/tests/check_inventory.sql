select *
from {{ ref('replenishment') }}
where p7 < 0 or p14 < p7 or p30 < p14
   or reserve < 0 or target_stock < 0
   or (isNull(stock) and isNotNull(reorder))
