# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately through GitHub Private
Vulnerability Reporting / Security Advisories for this repository:

<https://github.com/jaxver/test-audit/security/advisories/new>

Do not open a public issue for security-sensitive reports. Include a concise
description, reproduction steps, and affected version or commit so the report
can be evaluated and addressed promptly.

## Threat Model Notes

- Default static scanning reads source files on disk via Git-tracked file
  discovery and never imports or executes the tests it scans.
- Passing `--run-mutations` executes `pytest` against an isolated temporary copy
  of the target repository. Only run `--run-mutations` on trusted checkouts.
- Evidence ingestion (`--evidence`) parses local report files offline and does
  not upload source code or reports.
