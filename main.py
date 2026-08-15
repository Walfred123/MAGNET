import argparse
import json
import os
from pathlib import Path

os.environ['NUMEXPR_MAX_THREADS'] = '48'


def load_overrides(paths):
    """Load and merge JSON/YAML overrides from left to right."""
    merged = {}
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as handle:
            if path.suffix.lower() == ".json":
                payload = json.load(handle)
            elif path.suffix.lower() in {".yaml", ".yml"}:
                import yaml
                payload = yaml.safe_load(handle)
            else:
                raise ValueError("config files must be JSON or YAML: {}".format(path))
        if not isinstance(payload, dict):
            raise ValueError("config root must be an object: {}".format(path))
        merged.update(payload)
    return merged


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Train MAGNET/SOIL with dataset, model, and run-specific configuration layers.")
    parser.add_argument('--model', '-m', default='MAGNET', choices=['MAGNET', 'SOIL'])
    parser.add_argument('--dataset', '-d', default='baby',
                        choices=['baby', 'sports', 'clothing', 'elec', 'microlens'])
    parser.add_argument('--config', action='append', default=[],
                        help='JSON/YAML override; repeat to merge multiple files left-to-right')
    parser.add_argument('--config-json', action='append', default=[],
                        help='backward-compatible alias for --config')
    parser.add_argument('--data-root', help='public dataset root (overrides data_path)')
    parser.add_argument('--run-dir', help='directory for checkpoints and run artifacts')
    parser.add_argument('--seed', type=int,
                        help='single optimization seed; required when a profile lists multiple seeds')
    parser.add_argument('--gpu-id', type=int, help='visible CUDA device index')
    parser.add_argument('--cpu', action='store_true', help='force CPU execution')
    parser.add_argument('--evaluate-test', action='store_true',
                        help='evaluate test split once after validation-selected training')
    parser.add_argument('--print-config', action='store_true',
                        help='resolve and print configuration without loading data')
    args = parser.parse_args()

    config_dict = load_overrides(args.config + args.config_json)
    if args.data_root:
        config_dict['data_path'] = os.path.abspath(args.data_root)
    if args.run_dir:
        config_dict['run_dir'] = args.run_dir
    if args.seed is not None:
        config_dict['seed'] = [args.seed]
    if args.gpu_id is not None:
        config_dict['gpu_id'] = args.gpu_id
    if args.cpu:
        config_dict['use_gpu'] = False
    if args.evaluate_test:
        config_dict['evaluate_test'] = True

    if args.print_config:
        from utils.configurator import Config
        print(Config(args.model, args.dataset, config_dict))
        raise SystemExit(0)

    configured_seeds = config_dict.get('seed')
    if isinstance(configured_seeds, list) and len(configured_seeds) != 1:
        parser.error(
            "training through main.py requires exactly one seed; pass --seed or use "
            "scripts/run_repeated.py for a multi-seed profile")

    from utils.quick_start import quick_start
    quick_start(model=args.model, dataset=args.dataset, config_dict=config_dict, save_model=True)
