## What changed?

<!-- Explain the problem, the change and any config or interface changes.
Link the relevant issue. Mention breaking changes and follow-up work. -->

## How did you test it?

<!-- Include the commands, environment and results. For training changes,
include relevant metrics or logs. Mention checks you could not run. -->

- [ ] I ran the relevant behavior tests and checked import order and types.
- [ ] I updated the documentation for any changes to user-facing behavior or commands.

Pytest discovers tests automatically. Changes to examples and configs need no
test registration. The [developer guide](https://platodocs.netlify.app/development/#fast-ci-and-full-qualification)
covers the pull request checks, including a two-client socket round, and the
weekly and manual qualification runs.
