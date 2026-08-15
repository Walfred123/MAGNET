# Security and data disclosure

Please do not open public issues containing private dataset links, access tokens, internal hostnames,
cluster URLs, personal absolute paths, or proprietary logs. Report sensitive findings privately to
the repository maintainers.

The public release intentionally excludes internal infrastructure integration. Use `--data-root`,
`--run-dir`, and ordinary local/cluster launch tooling rather than embedding credentials or host
addresses in configuration files.

