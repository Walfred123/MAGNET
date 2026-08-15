import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from utils.configurator import Config
from utils.dataset import RecDataset
from utils.dataloader import TrainDataLoader, EvalDataLoader
from utils.utils import init_seed, get_model, get_trainer


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--config", required=True)
parser.add_argument("--run-dir", required=True)
parser.add_argument("--gpu-id", type=int, default=None)
args = parser.parse_args()

run_dir = Path(args.run_dir)
output_path = run_dir / "test_once.json"
if output_path.exists():
    print(output_path.read_text())
    raise SystemExit(0)

config_path = Path(args.config)
config_dict = json.loads(config_path.read_text())
seed = config_dict.get("seed", 2025)
if isinstance(seed, list):
    if len(seed) != 1:
        raise ValueError("one seed per final evaluation is required")
    seed = seed[0]
config_dict["seed"] = seed
if args.gpu_id is not None:
    config_dict["gpu_id"] = args.gpu_id
config_dict["evaluate_test"] = False

config = Config("MAGNET", args.dataset, config_dict)
init_seed(seed)
dataset = RecDataset(config)
train_dataset, _, test_dataset = dataset.split()
# RecDataset initializes inter_num lazily in __str__; quick_start performs
# the same calls while logging split statistics before constructing loaders.
str(train_dataset)
str(test_dataset)
train_data = TrainDataLoader(
    config, train_dataset, batch_size=config["train_batch_size"], shuffle=True)
test_data = EvalDataLoader(
    config, test_dataset, additional_dataset=train_dataset,
    batch_size=config["eval_batch_size"])
train_data.pretrain_setup()

model = get_model(config["model"])(config, train_data).to(config["device"])
checkpoint_path = run_dir / "best.pt"
checkpoint = torch.load(checkpoint_path, map_location=config["device"], weights_only=False)
model.load_state_dict(checkpoint["model"])
trainer = get_trainer(config["model"])(config, model)
start = time.time()
result = trainer.evaluate(test_data, is_test=True)
elapsed = time.time() - start

payload = {
    "dataset": args.dataset,
    "config_id": checkpoint.get("config_id"),
    "seed": seed,
    "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
    "best_valid_score": float(checkpoint["best_valid_score"]),
    "best_valid_result": checkpoint["best_valid_result"],
    "test_result": result,
    "test_seconds": elapsed,
    "checkpoint_sha256": sha256(checkpoint_path),
    "config_sha256": sha256(config_path),
}
temp_path = str(output_path) + ".tmp"
with open(temp_path, "w") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
os.replace(temp_path, output_path)
print(json.dumps(payload, sort_keys=True))
