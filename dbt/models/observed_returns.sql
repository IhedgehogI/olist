select
    cutoff,
    count() as customers,
    sum(`repeat`) as repeat_buyers,
    avg(`repeat`) as repeat_rate
from {{ source('retail', 'repeat_labels') }}
group by cutoff
