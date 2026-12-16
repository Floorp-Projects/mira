"""Loopback-only deployment with no platform credentials."""

from mira.config import set_global_defaults
from mira.platforms.server import create_app

set_global_defaults("/etc/mira/mira.yaml")
app = create_app()
