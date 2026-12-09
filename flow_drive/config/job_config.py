"""Write the config.yaml of one training or simulation job, and resolve MLflow runs.

config.yaml in the repo is never edited for a run: each job gets its own copy, which train.sh and
sim_flow_drive_planner.sh export as FLOW_DRIVE_CONFIG_PATH. This module writes that copy:

    python -m flow_drive.config.job_config train --data DIR [--alt-data DIR --alt-list L[:W] ...] OUT [K=V ...]
    python -m flow_drive.config.job_config sim --data DIR --run RUN_DIR --epoch E OUT [K=V ...]
    python -m flow_drive.config.job_config resolve MLRUNS RUN EPOCH ...

train    data paths, the optional generated data set (source 2) and overrides.
sim      data paths, the architecture the run was trained with (its logged MLflow params), checked
         tensor by tensor against the checkpoint, and overrides.
resolve  run id or run name -> "run_id epoch ..." with "last" expanded; fails on a missing
         checkpoint or an ambiguous name.

Overrides are "section.key=value" with YAML values (true, 3, 0.5, cls, null), whitespace-separated, '#'
starts a comment. The key must exist in config.yaml and the value must keep its type, so a typo fails
here instead of being ignored.
"""

import argparse
import glob
import os
import re
import sys

import yaml

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")

# Sections that define the model: a simulation takes them from the run.
MODEL_SECTIONS = ("encoder", "diffuser", "inference")
# data_processing keys that only matter for training; every other scalar key (agent_num, lane_len,
# route_polyline_radius_m, ...) shapes the model inputs and is taken from the run as well.
TRAINING_ONLY = {"augment_prob", "augment_mode", "weighted_sampling", "balance_mode"}
# Keys added after older runs were trained, so those runs did not log them: the value they used.
LEGACY_VALUES = {
    # Before the flag existed, the gated residual came with route_fusion_binary.
    "encoder.route_gated_residual": lambda cfg: cfg["encoder"]["route_fusion_binary"],
    # Before the flag existed, step distances were measured from the previous maneuver.
    "encoder.route_cumulative_distance": lambda cfg: False,
    "encoder.route_token_pool": lambda cfg: "cls",
    "encoder.route_step_pose": lambda cfg: True,
}


# --- config access ---------------------------------------------------------------------------------


def _get(cfg, dotted):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


def _set(cfg, dotted, value):
    *parents, key = dotted.split(".")
    node = cfg
    for part in parents:
        node = node[part]
    node[key] = value


def _same_type(old, new):
    if old is None or new is None:
        return True
    if isinstance(old, bool) or isinstance(new, bool):
        return isinstance(old, bool) and isinstance(new, bool)
    if isinstance(old, float):
        return isinstance(new, (int, float))
    return type(old) is type(new)


def split_overrides(args):
    """Arguments may each hold several overrides, one per line or whitespace-separated; '#' comments."""
    return [token for arg in args for line in arg.splitlines() for token in line.split("#", 1)[0].split()]


def apply_overrides(cfg, overrides):
    for item in split_overrides(overrides):
        key, sep, raw = item.partition("=")
        if not sep:
            sys.exit(f"override '{item}' is not section.key=value")
        try:
            old = _get(cfg, key)
        except KeyError:
            sys.exit(f"override '{item}': config.yaml has no key '{key}'")
        new = yaml.safe_load(raw)
        if not _same_type(old, new):
            sys.exit(f"override '{item}': {key} is {type(old).__name__} ({old!r}), got {new!r}")
        _set(cfg, key, new)


# --- data ------------------------------------------------------------------------------------------


def _require(path, what):
    if not os.path.exists(path):
        sys.exit(f"missing {what}: {path}")


def set_data_paths(cfg, data, nuplan_data, nuplan_maps):
    """Point config.yaml at the processed data root ($FLOWDRIVE_DATA: train/, val14/, ...)."""
    dp = cfg["data_processing"]
    dp["train_data"]["path"] = os.path.join(data, "train")
    dp["val_data_path"] = os.path.join(data, "val14")
    if nuplan_data:
        dp["data_original_path"] = os.path.join(nuplan_data, "nuplan-v1.1", "splits", "trainval")
    if nuplan_maps:
        dp["map_original_path"] = nuplan_maps


def set_alt_data(cfg, data, alt_dir, alt_lists):
    """Source 2: a generated set in $FLOWDRIVE_DATA (or an absolute path) with weighted manifests."""
    dp = cfg["data_processing"]
    if not alt_dir:
        dp["alt_data"]["path"] = None
        return
    path = alt_dir if os.path.isabs(alt_dir) else os.path.join(data, alt_dir)
    lists = []
    for item in alt_lists or ["scenarios_training.json"]:
        name, _, weight = item.partition(":")
        lists.append({"list": name, "weight": float(weight or 1.0)})
    dp["alt_data"]["path"] = path
    dp["alt_data"]["lists"] = lists


def check_train_data(cfg):
    dp = cfg["data_processing"]
    train = dp["train_data"]
    sources = [(train["path"], train["list"], None)]
    if dp["alt_data"]["path"]:
        sources += [(dp["alt_data"]["path"], e["list"], e["weight"]) for e in dp["alt_data"]["lists"]]
    for path, manifest, _ in sources:
        _require(os.path.join(path, manifest), "manifest")
        _require(os.path.join(path, train["route_index"]), "routing index")
    _require(os.path.join(train["path"], train["route_data"]), "routing data")
    # One line to check a run's data at a glance (and to grep for).
    line = " | ".join(
        f"{i} {os.path.join(p, m)}" + ("" if w is None else f" weight {w:g}")
        for i, (p, m, w) in enumerate(sources, 1)
    )
    print(f"data sources: {line}")


def check_val_data(cfg):
    dp = cfg["data_processing"]
    for key in ("route_data", "route_index"):
        _require(os.path.join(dp["val_data_path"], dp["train_data"][key]), "validation routing file")


# --- runs ------------------------------------------------------------------------------------------


def resolve_run(mlruns, ref):
    """Run id or run name -> run id. A name must be unique among the active runs."""
    if os.path.isdir(os.path.join(mlruns, ref)):
        return ref
    matches = []
    for meta in glob.glob(os.path.join(mlruns, "*", "meta.yaml")):
        run_dir = os.path.dirname(meta)
        name_file = os.path.join(run_dir, "tags", "mlflow.runName")
        if not os.path.exists(name_file) or open(name_file).read().strip() != ref:
            continue
        info = yaml.safe_load(open(meta))
        if info.get("lifecycle_stage") == "active":
            matches.append((info.get("start_time") or 0, os.path.basename(run_dir)))
    if not matches:
        sys.exit(f"no MLflow run with id or name '{ref}' in {mlruns}")
    if len(matches) > 1:
        ids = ", ".join(run_id for _, run_id in sorted(matches, reverse=True)[:3])
        sys.exit(f"run name '{ref}' is ambiguous ({len(matches)} runs, newest: {ids}, ...); use the run id")
    return matches[0][1]


def checkpoint_path(run_dir, epoch):
    return os.path.join(run_dir, "artifacts", "checkpoints", f"epoch_{epoch}_checkpoint.pth")


def resolve_epochs(run_dir, epochs):
    found = sorted(
        int(m.group(1))
        for f in glob.glob(checkpoint_path(run_dir, "*"))
        if (m := re.search(r"epoch_(\d+)_checkpoint\.pth$", f))
    )
    resolved = []
    for epoch in epochs:
        if epoch == "last":
            if not found:
                sys.exit(f"no checkpoints in {run_dir}")
            epoch = found[-1]
        epoch = int(epoch)
        _require(checkpoint_path(run_dir, epoch), "checkpoint")
        resolved.append(epoch)
    return resolved


def _parse_logged(raw, default):
    if isinstance(default, bool):
        return raw == "True"
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, str):
        return raw
    return None if raw == "None" else yaml.safe_load(raw)


def apply_run_architecture(cfg, run_dir):
    """Copy the model-defining params a run logged (MLflow names them section_key) into cfg."""
    params_dir = os.path.join(run_dir, "params")
    sections = {s: cfg[s] for s in MODEL_SECTIONS}
    sections["data_processing"] = {
        k: v
        for k, v in cfg["data_processing"].items()
        if k not in TRAINING_ONLY and not k.endswith("_path") and not isinstance(v, (dict, list))
    }
    assumed = []
    for section, keys in sections.items():
        for key, default in keys.items():
            logged = os.path.join(params_dir, f"{section}_{key}")
            if os.path.exists(logged):
                value = _parse_logged(open(logged).read().strip(), default)
            elif f"{section}.{key}" in LEGACY_VALUES:
                value = LEGACY_VALUES[f"{section}.{key}"](cfg)
                assumed.append(f"{section}.{key}={value} (not logged, value of older runs)")
            else:
                value = default
                assumed.append(f"{section}.{key}={value} (not logged, config.yaml default)")
            cfg[section][key] = value
    return assumed


def check_checkpoint(cfg, ckpt_path, assumed):
    """Fail unless every model tensor matches the checkpoint in shape.

    The EMA loader zips parameters and shadow tensors without checking them, so a wrong
    architecture flag would otherwise load silently into a different model.
    """
    import torch
    from box import ConfigBox

    from flow_drive.utils.train_utils import _resolve_default_paths, get_diffuser, get_encoder

    params = _resolve_default_paths(ConfigBox(cfg))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    decoder_key = "ema_decoder_state_dict" if "ema_decoder_state_dict" in ckpt else "ema_state_dict"
    for name, model, key in (
        ("encoder", get_encoder(params), "ema_encoder_state_dict"),
        ("decoder", get_diffuser(params), decoder_key),
    ):
        want = [tuple(t.shape) for t in ckpt[key]["shadow_params"]]
        have = [tuple(p.shape) for p in model.parameters()]
        if want != have:
            hint = "\n  ".join(assumed) or "(all keys logged)"
            sys.exit(
                f"{ckpt_path}: the {name} built from the run's params does not match the checkpoint "
                f"({len(have)} vs {len(want)} tensors). Keys not taken from the run:\n  {hint}\n"
                "Fix the wrong one with SIM_CONFIG."
            )


# --- commands --------------------------------------------------------------------------------------


def write(cfg, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "sim"):
        p = sub.add_parser(name)
        # Options first: argparse takes OUT and the overrides as one block of positionals.
        p.add_argument("out", help="config file to write")
        p.add_argument("overrides", nargs="*", help="section.key=value")
        p.add_argument("--data", required=True, help="processed data root (train/, val14/, ...)")
        p.add_argument("--nuplan-data", help="nuPlan dataset root ($NUPLAN_DATA_ROOT)")
        p.add_argument("--nuplan-maps", help="nuPlan maps root ($NUPLAN_MAPS_ROOT)")
        if name == "train":
            p.add_argument("--alt-data", help="generated set: folder in --data or absolute path")
            p.add_argument("--alt-list", action="append", help="manifest[:weight], repeatable")
        else:
            p.add_argument("--run", required=True, help="MLflow run directory")
            p.add_argument("--epoch", required=True, type=int)
    p = sub.add_parser("resolve")
    p.add_argument("mlruns", help="MLflow experiment directory (mlruns/0)")
    p.add_argument("run", help="run id or run name")
    p.add_argument("epochs", nargs="+", help="epochs or 'last'")
    args = parser.parse_args()

    if args.command == "resolve":
        run_id = resolve_run(args.mlruns, args.run)
        epochs = resolve_epochs(os.path.join(args.mlruns, run_id), args.epochs)
        print(run_id, *epochs)
        return

    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    set_data_paths(cfg, args.data, args.nuplan_data, args.nuplan_maps)
    if args.command == "train":
        set_alt_data(cfg, args.data, args.alt_data, args.alt_list)
        apply_overrides(cfg, args.overrides)
        check_train_data(cfg)
    else:
        assumed = apply_run_architecture(cfg, args.run)
        apply_overrides(cfg, args.overrides)
        check_val_data(cfg)
        check_checkpoint(cfg, checkpoint_path(args.run, args.epoch), assumed)
        for line in assumed:
            print(f"  assumed {line}")
    write(cfg, args.out)


if __name__ == "__main__":
    main()
