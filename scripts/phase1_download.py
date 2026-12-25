import time, sys
sys.path.insert(0, "src")
from spatial.data import load_dataset
t = time.time()
ds = load_dataset()
print("dataset dir", ds.dataset_dir, "val", ds.val_timestamp, "test", ds.test_timestamp, flush=True)
db = ds.get_db()
print("db loaded", {k: len(v.df) for k, v in db.table_dict.items()}, flush=True)
print("tasks", ds.get_task_names(), flush=True)
print("seconds", round(time.time() - t, 1))
