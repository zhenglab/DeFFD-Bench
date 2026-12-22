"""YAML configuration with explicit CLI overrides and deferred interpolation."""
import argparse
import os
from omegaconf import OmegaConf


def flatten_dict(dictionary, delimiter='.'):
    flat = {}
    for key, value in dictionary.items():
        if isinstance(value, dict) and value:
            flat.update({f'{key}{delimiter}{k}': v for k, v in flatten_dict(value, delimiter).items()})
        else:
            flat[key] = value
    return flat


def nested_set(dictionary, keys, value):
    for key in keys[:-1]:
        dictionary = dictionary.setdefault(key, {})
    dictionary[keys[-1]] = value


def warn_print(value):
    print(value)


def parse_bool(value):
    if value.lower() in ('true', '1', 'yes'):
        return True
    if value.lower() in ('false', '0', 'no'):
        return False
    raise argparse.ArgumentTypeError('Expected true or false')


def get_params(to_dict=False, **new_kwargs):
    """Priority: explicit CLI > new_kwargs > YAML; preserve ${...} references."""
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('-c', '--config', default='cfg.yaml')
    known, _ = bootstrap.parse_known_args()
    config = OmegaConf.load(known.config)
    config.merge_with(OmegaConf.create(new_kwargs))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', default=known.config)
    parser.add_argument('--distributed', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--local_rank', '--local-rank', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--world_size', type=int, default=argparse.SUPPRESS)
    raw = OmegaConf.to_container(config, resolve=False)
    for key, raw_value in flatten_dict(raw).items():
        if key in ('config', 'distributed', 'local_rank', 'world_size'):
            continue
        # Resolve only to infer types. Never merge resolved defaults back into YAML.
        value = OmegaConf.select(config, key)
        kwargs = {'dest': key, 'default': argparse.SUPPRESS}
        if isinstance(value, bool):
            kwargs['type'] = parse_bool
        elif isinstance(raw_value, (list, tuple)):
            kwargs.update(nargs='+', type=type(value[0]) if len(value) else str)
        elif isinstance(raw_value, dict):
            kwargs['type'] = OmegaConf.create
        else:
            kwargs['type'] = str if value is None else type(value)
        parser.add_argument('--' + key, **kwargs)
    overrides = vars(parser.parse_args())
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, merge=False, force_add=True)
    for key, default in (('distributed', 1), ('local_rank', int(os.environ.get('LOCAL_RANK', 0))), ('world_size', int(os.environ.get('WORLD_SIZE', 1)))):
        if key not in config:
            config[key] = default
    return OmegaConf.to_container(config, resolve=True) if to_dict else config
