from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64
from feast.value_type import ValueType

user = Entity(name="user", value_type=ValueType.STRING, join_keys=["uid"])
source = FileSource(
    path=str(Path(__file__).resolve().parents[1] / "data" / "gold" / "feast.parquet"),
    timestamp_field="event_timestamp",
)
profile = FeatureView(
    name="customer_history",
    entities=[user],
    ttl=timedelta(days=91),
    schema=[
        Field(name="monetary", dtype=Float64),
        Field(name="frequency", dtype=Int64),
        Field(name="recency", dtype=Int64),
    ],
    source=source,
    online=True,
)
