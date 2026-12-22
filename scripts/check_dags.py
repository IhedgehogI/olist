"""Validate local task entry points and the dependency chain without executing tasks."""

from importlib.util import find_spec
from pathlib import Path
from shlex import split

from airflow.models import DagBag
from airflow.operators.bash import BashOperator

ROOT = Path(__file__).resolve().parents[1]
CHAINS = {
    "retail_ingest": ("snapshot", "events", "quality", "train"),
    "retail_train": (
        "churn",
        "feast",
        "repeat",
        "uplift",
        "demand",
        "rank",
        "monitor",
        "release",
        "report",
        "publish",
    ),
}


def check_command(task: BashOperator) -> None:
    assert Path(task.cwd) == ROOT, task.task_id
    program, argument, entry = split(task.bash_command)
    if program == "python":
        assert argument == "-m" and find_spec(entry) is not None, entry
    else:
        assert program == "bash" and (ROOT / argument).is_file(), argument
        assert entry == task.task_id


def main():
    bag = DagBag(dag_folder=str(ROOT / "dags"), include_examples=False)
    assert not bag.import_errors, bag.import_errors
    assert bag.dags.keys() == CHAINS.keys()
    for name, chain in CHAINS.items():
        dag = bag.dags[name]
        dag.validate()
        assert set(dag.task_ids) == set(chain), name
        for index, task_id in enumerate(chain):
            task = dag.get_task(task_id)
            assert task.downstream_task_ids == set(chain[index + 1 : index + 2]), task_id
            if isinstance(task, BashOperator):
                check_command(task)
        print(name, " → ".join(chain))
    assert bag.dags["retail_ingest"].get_task("train").trigger_dag_id == "retail_train"


if __name__ == "__main__":
    main()
