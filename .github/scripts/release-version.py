# Release Versioning Support Script
# Joe Stanley | 2021-2026

"""Check the current release version."""

import re

import requests
from requests.exceptions import RequestException

USERNAME = 'engineerjoe440'
REPO = 'electricpy'

try:
    import electricpy as ep
except ImportError:
    import os
    import sys
    sys.path.insert(0, os.getcwd())
    import electricpy as ep


response = requests.get(
    f"https://api.github.com/repos/{USERNAME}/{REPO}/releases/latest"
)

try:
    latest = response.json()["name"]
    latest = re.findall(r'v\d\.\d\.\d', latest)[0]
except (RequestException, KeyError, IndexError):
    latest = '0.0.0'

# Verify Version is Newer
version = f"v{ep._version_}"
if version <= latest:
    raise ValueError(
        f"Module version ({version}) is not newer than previous release "
        f"({latest})!"
    )
else:
    print(version)
