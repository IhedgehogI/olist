select *
from {{ ref('retention') }}
where retention not between 0 and 1 or (age_months = 0 and retention != 1)
