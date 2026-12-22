# Data

Put the four competition files here, as downloaded from Moodle (names unchanged):

| File | What it is |
|---|---|
| `train.csv` | one row per purchase with the target `repeat_purchase_90d` |
| `test.csv` | later purchases to predict (986 rows, no target) |
| `clientes.csv` | one row per customer (profile columns) |
| `sample_submission.csv` | the submission format (`ID,repeat_purchase_90d`) |

The notebooks read them from `../data/` when run from `notebooks/`. The data files are not in the
repository.
