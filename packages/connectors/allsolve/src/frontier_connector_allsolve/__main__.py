# SPDX-License-Identifier: Apache-2.0
"""``python -m frontier_connector_allsolve list projects | plan <source>``."""

import sys

from frontier_connectors.cloud import main

from .importer import AllsolveImporter

sys.exit(main(AllsolveImporter))
