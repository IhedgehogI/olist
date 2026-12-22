select
    product_id,
    stock,
    p7,
    p14,
    p30,
    reserve,
    target_stock,
    reorder,
    multiIf(
        isNull(stock), 'awaiting_stock',
        reorder > 0, 'replenish',
        'covered'
    ) as stock_status
from {{ source('retail', 'inventory') }}
