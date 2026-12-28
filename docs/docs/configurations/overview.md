In Plato, all configuration settings are read from a configuration file when the clients and the servers launch, and the configuration file follows the TOML format for the sake of simplicity and readability. This section introduces all the possible settings in the configuration file, including the optional `[evaluation]` block for structured benchmark integrations such as Lighteval.

!!! note "Required sections"
    A configuration file needs the sections `[clients]`, `[server]`, `[data]`, `[trainer]` and `[algorithm]`. Runs with a PyTorch optimizer also need `[parameters]`.
