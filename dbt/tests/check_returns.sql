select *
from {{ ref('observed_returns') }}
where repeat_buyers > customers or repeat_rate not between 0 and 1
