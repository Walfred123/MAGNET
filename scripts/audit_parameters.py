#!/usr/bin/env python3
"""Audit Table 12 trainable parameters from final instantiated models.

The command loads the released dataset files and paper profiles, constructs the
same model classes used by training, and counts only tensors with
``requires_grad=True``. It also verifies that MAGNET-SV and MAGNET-DV expose
identical trainable parameter names and shapes on each dataset.
"""

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_PROFILES = {
    "magnet_sv": PROJECT_ROOT / "configs/paper/magnet_sv.json",
    "magnet_dv": PROJECT_ROOT / "configs/paper/magnet_dv.json",
}


def magnet_default_formula(n_users, n_items, visual_dim, text_dim,
                           embedding_dim=64, num_experts=9,
                           router_use_modality=True):
    """Return the default scalar-MLP MAGNET parameter breakdown."""
    # The behavior-only control zero-masks A/S slots but retains the same 6d
    # gate, so router shape/count is independent of router_use_modality.
    router_sources = 6
    expert_params = num_experts * (
        (2 * embedding_dim) * embedding_dim + embedding_dim
        + embedding_dim + 1
    )
    return OrderedDict([
        ("user_embedding", n_users * embedding_dim),
        ("item_embedding", n_items * embedding_dim),
        ("behavior_projection", embedding_dim * embedding_dim + embedding_dim),
        ("image_projection", visual_dim * embedding_dim + embedding_dim),
        ("text_projection", text_dim * embedding_dim + embedding_dim),
        ("experts", expert_params),
        ("router", router_sources * embedding_dim * num_experts + num_experts),
    ])


def soil_default_formula(n_users, n_items, visual_dim, text_dim,
                         embedding_dim=64):
    """Return the released SOIL trainable-parameter breakdown.

    The pretrained image/text embedding tables are frozen and therefore do not
    appear here.
    """
    return OrderedDict([
        ("user_embedding", n_users * embedding_dim),
        ("item_embedding", n_items * embedding_dim),
        ("image_projection", visual_dim * embedding_dim + embedding_dim),
        ("text_projection", text_dim * embedding_dim + embedding_dim),
        ("attention", embedding_dim * embedding_dim + embedding_dim + embedding_dim),
        ("image_gate", embedding_dim * embedding_dim + embedding_dim),
        ("text_gate", embedding_dim * embedding_dim + embedding_dim),
    ])


def trainable_signature(model):
    return OrderedDict(
        (name, {"shape": list(parameter.shape), "numel": parameter.numel()})
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )


def frozen_signature(model):
    return OrderedDict(
        (name, {"shape": list(parameter.shape), "numel": parameter.numel()})
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    )


def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def instantiate(model_name, dataset_name, profile, data_root, seed, gpu_id):
    # Keep --help and formula tests usable without the numerical dependencies.
    sys.path.insert(0, str(PROJECT_ROOT))
    from utils.configurator import Config
    from utils.dataloader import TrainDataLoader
    from utils.dataset import RecDataset
    from utils.utils import get_model, init_seed

    overrides = load_json(profile) if profile is not None else {}
    overrides.update({
        "data_path": str(data_root.resolve()),
        "seed": [int(seed)],
        "gpu_id": int(gpu_id),
        "use_gpu": True,
        "evaluate_test": False,
        "config_id": "parameter_audit_{}_{}".format(
            dataset_name, model_name.lower()),
    })
    config = Config(model_name, dataset_name, overrides)
    init_seed(seed)
    dataset = RecDataset(config)
    train_dataset, _, _ = dataset.split()
    train_data = TrainDataLoader(
        config,
        train_dataset,
        batch_size=config["train_batch_size"],
        shuffle=False,
    )
    model = get_model(model_name)(config, train_data).to(config["device"])
    return config, model


def audit_instance(label, model_name, dataset_name, profile, data_root,
                   seed, gpu_id):
    config, model = instantiate(
        model_name, dataset_name, profile, data_root, seed, gpu_id)
    trainable = trainable_signature(model)
    frozen = frozen_signature(model)
    total = sum(row["numel"] for row in trainable.values())
    visual_dim = int(model.v_feat.shape[1])
    text_dim = int(model.t_feat.shape[1])
    common = {
        "n_users": int(model.n_users),
        "n_items": int(model.n_items),
        "visual_dim": visual_dim,
        "text_dim": text_dim,
        "embedding_dim": int(config["embedding_size"]),
    }
    if model_name == "MAGNET":
        formula = magnet_default_formula(
            common["n_users"], common["n_items"], visual_dim, text_dim,
            embedding_dim=common["embedding_dim"],
            num_experts=int(config["num_experts"]),
            router_use_modality=str(config["router_use_modality"]).lower()
            in {"1", "true", "yes", "y"},
        )
    else:
        formula = soil_default_formula(
            common["n_users"], common["n_items"], visual_dim, text_dim,
            embedding_dim=common["embedding_dim"],
        )
    formula_total = sum(formula.values())
    if total != formula_total:
        raise RuntimeError(
            "{} actual/formula mismatch: {} != {}".format(
                label, total, formula_total))
    return {
        "label": label,
        "model": model_name,
        "dataset": dataset_name,
        "view_mode": config["view_mode"] if model_name == "MAGNET" else None,
        **common,
        "trainable_parameters": total,
        "params_million_1e6": total / 1_000_000.0,
        "params_million_rounded_1dp": round(total / 1_000_000.0, 1),
        "formula_breakdown": formula,
        "named_trainable_parameters": trainable,
        "named_frozen_parameters": frozen,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="directory whose children are the dataset directories")
    parser.add_argument("--datasets", nargs="+", default=["baby", "elec"],
                        choices=["baby", "elec"])
    parser.add_argument("--methods", nargs="+",
                        default=["soil", "magnet_sv", "magnet_dv"],
                        choices=["soil", "magnet_sv", "magnet_dv"])
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--gpu-id", type=int, default=0,
                        help="SOIL's released graph loader requires CUDA")
    parser.add_argument("--output", type=Path,
                        help="optional JSON destination; stdout is always printed")
    args = parser.parse_args()

    specs = {
        "soil": ("SOIL", None),
        "magnet_sv": ("MAGNET", PAPER_PROFILES["magnet_sv"]),
        "magnet_dv": ("MAGNET", PAPER_PROFILES["magnet_dv"]),
    }
    rows = []
    for dataset_name in args.datasets:
        dataset_rows = []
        for label in args.methods:
            model_name, profile = specs[label]
            row = audit_instance(
                label, model_name, dataset_name, profile,
                args.data_root, args.seed, args.gpu_id)
            rows.append(row)
            dataset_rows.append(row)
        signatures = {
            row["label"]: row["named_trainable_parameters"]
            for row in dataset_rows if row["label"].startswith("magnet_")
        }
        if {"magnet_sv", "magnet_dv"}.issubset(signatures):
            if signatures["magnet_sv"] != signatures["magnet_dv"]:
                raise RuntimeError(
                    "{} MAGNET-SV/DV trainable signatures differ".format(
                        dataset_name))

    payload = {
        "definition": "sum(p.numel() for p in model.parameters() if p.requires_grad)",
        "million_unit": 1_000_000,
        "sv_dv_signature_check": True,
        "rows": rows,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
