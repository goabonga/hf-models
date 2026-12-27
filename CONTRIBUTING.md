# Contributing

## Commits

- One logical change per commit, which passes the checks of the [README](README.md#development) and
  can be reverted alone.
- [Conventional Commits](https://www.conventionalcommits.org/): `feat`, `fix`, `perf`, `refactor`,
  `test`, `docs`, `build`, `ci`, `chore`, `style`, `revert`. The versions are computed from them:
  `feat` is a minor one, `fix`, `perf` and `revert` are patches.
- Commits are signed. The `resign` label signs the ones of a pull request.
- Versions, changelogs and tags are written by the pipelines, never by hand.

## Scopes

| Scope | What it covers |
| --- | --- |
| the name of a project | its directory of `projects/` |
| `infra` | `infra/` |
| `hub` | what plans and deploys the repositories of the Hub, and starts the jobs |
| `release` | the versions and the releases |
| `github` | the checks and the settings of the GitHub repository |
| `deps`, `deps-dev` | the updates of Dependabot |
