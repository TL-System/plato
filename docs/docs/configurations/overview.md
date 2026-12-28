In Plato, all configuration settings are read from a configuration file when the clients and the servers launch, and the configuration file follows the TOML format for the sake of simplicity and readability. This section introduces all the possible settings in the configuration file, including the optional `[evaluation]` block for structured benchmark integrations such as Lighteval.

!!! note "Required sections"
    A configuration file needs the sections `[clients]`, `[server]`, `[data]`, `[trainer]` and `[algorithm]`. Runs with a PyTorch optimizer also need `[parameters]`.

!!! note "Misspelled settings"
    Plato ignores a setting that it does not know. If the name looks like a known one of the same section, the server warns at the start: `Unknown setting "server.random_sede". Did you mean "server.random_seed"?` Arguments in nested tables, such as those in `[parameters.optimizer]`, are not checked.
