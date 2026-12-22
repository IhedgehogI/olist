select
    cohort,
    age_months,
    buyers,
    retention,
    1 - retention as inactive_fraction
from {{ source('retail', 'cohorts') }}
