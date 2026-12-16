# SPDX-License-Identifier: Apache-2.0
"""Import Quanscient Allsolve fields through Frontier."""

from __future__ import annotations

from frontier_connectors.cloud import CloudImporter

from .connector import AllsolveConnector


class AllsolveImporter(CloudImporter):
    connector_class = AllsolveConnector
