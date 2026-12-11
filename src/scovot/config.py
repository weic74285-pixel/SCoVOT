"""Load the published configuration and translate legacy checkpoint settings."""
from importlib.resources import files
from pathlib import Path


def load_config(path=None):
    import yaml

    source = Path(path) if path else files("scovot").joinpath("config.yaml")
    with source.open(encoding="utf8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a YAML mapping.")
    # Parameter attribute names stay compatible with the evaluated checkpoints.
    if "spatial_hidden_dim" in config:
        config["gat_encoder_hidden"] = config.pop("spatial_hidden_dim")
    config.setdefault("gat_attention_heads", 4)  # unused by mean GraphSAGE
    return config
