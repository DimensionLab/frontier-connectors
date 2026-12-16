# Quanscient Allsolve for Frontier

Import one saved spatial field from a Quanscient Allsolve simulation. You can choose a
parameter sweep and a time step, then inspect the resulting mesh and field in Frontier.
The connector reads existing results. It never submits jobs or changes projects.

## Set up the connector

From a Frontier checkout, run `uv sync --package frontier-connector-allsolve --inexact`
and activate the workspace environment. The plugin uses the
[Allsolve Python SDK](https://github.com/Quanscient-Public/allsolve-sdk-python)
and Frontier's VTK connector. It ships separately from the open-tool bundle.

In Allsolve, go to **Settings → API keys**. Organization admins can use
**Settings → Organization → API keys**. Create a key with read access to the project.
On the machine that runs imports, save both parts under **Settings → Credentials →
Quanscient Allsolve** or run `frontier auth login allsolve`. For automation, supply
`ALLSOLVE_ACCESS_KEY` and `ALLSOLVE_SECRET_KEY` through your secret manager.
Keep keys out of reference files and command arguments. The plugin disables automatic
loading of local .env files.

The default service is `https://allsolve.quanscient.com`. For a private installation,
pass `--option api_url=https://your-trusted-host` explicitly to each command. Confirm
that your keys belong to that installation first.

## Find a field

Run the following commands in order, replacing PROJECT and SIMULATION with the IDs
returned by the preceding command. The first command includes projects created in the web interface and the SDK.
Use `--option page=2` to see the next page. If you already know the IDs, go straight to the outputs.

```sh
python -m frontier_connector_allsolve list projects
python -m frontier_connector_allsolve list simulations --option project=PROJECT
python -m frontier_connector_allsolve list outputs --option project=PROJECT --option simulation=SIMULATION
```

Choose a **field** output, such as Temperature. A scalar value output does not contain
a mesh. Preview the import without signing in or contacting the service.

```sh
python -m frontier_connectors import allsolve PROJECT/SIMULATION --option field=Temperature --dry-run
```

For a static result, omit the step. For a transient result, use `--option step=-1`
for the last stored step. Sweep and step indices start at zero.

```sh
python -m frontier_connectors import allsolve PROJECT/SIMULATION --option field=Temperature --option sweep=0 --option step=-1 --out datasets/temperature
```

For a reusable selection, save this as `temperature.allsolve.json` and pass the file
instead of PROJECT/SIMULATION and the selection options. TOML is also supported.

```json
{"provider":"allsolve","project_id":"PROJECT","simulation_id":"SIMULATION","field":"Temperature","sweep":0,"step":-1}
```

The download directory contains `frontier_cloud.json` and one VTKHDF file per partition.
Keep them together to reopen the download offline. The sidecar records the project,
simulation, job and requested selection. Parallel partitions remain separate zones.
After rerunning a simulation in Allsolve, repeat the import to fetch its new outputs.

## Validation and licence

Tested with generated VTKHDF meshes and simulated SDK calls. Live service validation
is pending. The connector is licensed under Apache-2.0. Cloud access requires a
Quanscient account.
