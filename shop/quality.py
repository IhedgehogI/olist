import os

os.environ["GX_ANALYTICS_ENABLED"] = "false"
os.environ["GE_USAGE_STATISTICS"] = "false"
from .common import OUT, write
from .lake import sales


def validate():
    import great_expectations as gx
    import great_expectations.expectations as gxe

    context = gx.get_context(mode="ephemeral")
    asset = context.data_sources.add_pandas("olist").add_dataframe_asset(name="sales")
    batch = asset.add_batch_definition_whole_dataframe("snapshot").get_batch(
        batch_parameters={"dataframe": sales()}
    )
    tests = [
        gxe.ExpectColumnValuesToNotBeNull(column="uid"),
        gxe.ExpectCompoundColumnsToBeUnique(column_list=["order_id", "order_item_id"]),
        gxe.ExpectColumnValuesToBeBetween(column="price", min_value=0.01, max_value=10000),
        gxe.ExpectTableRowCountToBeBetween(min_value=100000, max_value=120000),
    ]
    result = {type(t).__name__: bool(batch.validate(t).success) for t in tests}
    write(OUT / "expectations.json", result)
    if not all(result.values()):
        raise ValueError(result)


if __name__ == "__main__":
    validate()
