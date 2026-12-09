"""Google Colab integration layer (auth, balance, restore, keepalive, provisioning)."""

from __future__ import annotations

from collabosm.colab.auth import ColabAuth
from collabosm.colab.client import ColabClient
from collabosm.colab.compat import hf_token, hf_token_present

__all__ = [
    "ColabAuth",
    "ColabClient",
    "ColabProvisioner",
    "hf_token",
    "hf_token_present",
]


def __getattr__(name: str):
    if name == "ColabProvisioner":
        from collabosm.colab.provisioner import ColabProvisioner

        return ColabProvisioner
    raise AttributeError(name)
