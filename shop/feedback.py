"""Learn repeat purchase from actual delayed outcomes received by Spark."""

import duckdb
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .common import END, GOLD, OUT, ROOT, gpu, write
from .contracts import FEATURES
from .gpu import logistic, save_checkpoint
from .storage import parquet


def outcomes(snapshots):
    # Input timestamps in Silver are UTC, purchase cutoffs use São Paulo wall time.
    files = str(ROOT / "silver/events/day=*/*.parquet")
    with duckdb.connect() as db:
        return db.execute(
            """
            with purchases as (
                select distinct uid, timezone('America/Sao_Paulo',
                    timezone('UTC', event_time::timestamp)) as purchased
                from read_parquet(?)
                where version='olist' and kind='purchase'
            )
            select s.uid, s.cutoff, count(p.purchased)>0 as repeat
            from snapshots s left join purchases p
              on s.uid=p.uid and purchased>=cutoff
              and purchased<cutoff+interval 30 day
            group by s.uid,s.cutoff
            """,
            [files],
        ).df()


def run():
    gpu()
    frames = [
        pd.read_parquet(GOLD / f"{name}.parquet", columns=["uid", "cutoff", *FEATURES])
        for name in ("reference", "risk")
    ]
    train, test = frames
    if (
        train.cutoff.max() + pd.Timedelta(days=30) > test.cutoff.min()
        or test.cutoff.max() + pd.Timedelta(days=30) > END
    ):
        raise ValueError("Incomplete or overlapping outcome windows")
    labels = outcomes(pd.concat(frames, ignore_index=True))
    train, test = (f.merge(labels, on=["uid", "cutoff"], validate="one_to_one") for f in frames)
    if train.repeat.nunique() != 2 or test.repeat.nunique() != 2:
        raise ValueError("Missing purchase outcomes")
    state = {}
    p = logistic(train[FEATURES], train.repeat, test[FEATURES], state)
    save_checkpoint(state, ROOT / "repeat.pt")
    parquet(labels, GOLD / "repeat_labels.parquet")
    write(
        OUT / "feedback_model.json",
        dict(
            target="another order placed in next 30 days and ultimately delivered",
            model="CUDA logistic regression",
            train=len(train),
            test=len(test),
            observed=int(test.repeat.sum()),
            roc_auc=roc_auc_score(test.repeat, p),
            pr_auc=average_precision_score(test.repeat, p),
            brier=brier_score_loss(test.repeat, p),
        ),
    )


if __name__ == "__main__":
    run()
