# Security Policy

## Supported Versions

This is a research repository without formal releases. Security fixes, if
needed, are applied to the `main` branch only.

| Version | Supported          |
| ------- | ------------------ |
| main    | :white_check_mark: |

## Reporting a Vulnerability

If you discover a security vulnerability in this project — for example, an
issue in how commit data is collected, cached, or handled (`collect.py`),
or a dependency with a known vulnerability — please report it privately
rather than opening a public issue.

**Contact:** 7360nabil@gmail.com

Please include:

* A description of the vulnerability and its potential impact
* Steps to reproduce, if applicable
* Any suggested fix or mitigation

You should expect an initial response within a few days. This is a
single-maintainer research project, so timelines for a fix will vary with
severity, but you'll be kept informed of progress.

## Scope

This project mines publicly available commit metadata (author, timestamp,
repository) from public GitHub repositories via their public APIs/history.
It does not collect credentials, private repository data, or personal
information beyond what is already public in commit metadata. If you
believe data handling in `collect.py` or elsewhere exceeds this scope,
please report it as above.
