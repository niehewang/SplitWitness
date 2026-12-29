# Handling experimental artifacts

The deterministic keys and recipient indices in these examples support repeatable tests. Keep operational registration keys, clean adapters, identity mappings, credentials and training outputs outside the source directory.

Validate source archives and model revisions before loading them. Use isolated environments. Load the numeric NPZ files with `allow_pickle=False`. A checksum detects local differences from a manifest. It cannot authenticate the origin of a manifest received with the files.

If you identify a security or privacy problem, contact the maintainers through a private channel when one is available. Share only the affected file, the software revision and a minimal synthetic example. Do not post secrets, personal data, proprietary weights or raw user inputs in a public discussion.
