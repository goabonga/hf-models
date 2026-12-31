# hf-models

The projects that goabonga publishes on the Hugging Face Hub, and the pipelines that deploy them.

GitHub holds what makes them: the code, the cards and the description of the repositories. The
models and the datasets are only on the Hub: Hugging Face Jobs make them there, and propose them as
pull requests of the Hub.

| Project | On the Hub |
| --- | --- |
| [`flipper-llm`](projects/flipper-llm) | [model](https://huggingface.co/goabonga/flipper-llm), [dataset](https://huggingface.co/datasets/goabonga/flipper-llm), [Space](https://huggingface.co/spaces/goabonga/flipper-llm): language models that run on a Flipper Zero, and its screen to try them |

| Directory | Holds |
| --- | --- |
| `projects/<project>/<repository>/` | the card (`README.md`) of a repository of the Hub, and the app of a Space |
| `projects/<project>/jobs/` | the code that makes the datasets and the models, and `jobs.toml`, which says how to run it |
| `projects/<project>/lab/` | what prepares a dataset on a computer, when it needs hardware that Hugging Face does not have. It is not sent to the Hub |
| `infra/configs/<env>/config.yaml` | the repositories to create, and the directory that each one is described by |
| `infra/hub/`, `infra/modules/hub/` | what creates them, with OpenTofu, Terragrunt and the [`goabonga/huggingface`](https://github.com/goabonga/terraform-provider-huggingface) provider |
| `scripts/` | what the pipelines run |

## How a change reaches the Hub

### The repositories, their cards and the Spaces

1. A pull request into `main` runs the checks (`ci`).
2. Once it is merged, `main` signs its commits if needed, tests them, and releases each component
   that changed: version, changelog, tag and GitHub release.
3. `hub-plan` compares `main` with `hub/production`, the branch that says what is deployed, and the
   repositories with their description. If something differs, it opens a pull request into
   `hub/production`, with the plan and the commits to deploy.
4. Merging that pull request, then approving the job, starts `hub-apply`: it creates or changes the
   repositories, sends the cards and the Spaces, and releases the deployment as `hub-production`.

`hub-apply` only does what was reviewed. If `main` or the plan changed since, it applies nothing and
a new pull request opens. **Removing a repository from `config.yaml` deletes it from the Hub, with
everything it holds.**

### The datasets and the models

1. The workflow `jobs`, started by hand and approved, launches a job on Hugging Face, which runs the
   code of that commit of `main`. Jobs are
   [billed by the minute](https://huggingface.co/docs/hub/jobs-pricing).
2. The job opens a pull request on the Hub, whose description holds what to review.
3. Merging it on the Hub publishes it.

## flipper-llm

| Job | What it does | Its pull request |
| --- | --- | --- |
| `generate` | reads the [documentation of the Flipper Zero](https://docs.flipper.net/zero), and has a larger model write facts and the ways to ask for them | adds them to the dataset, and lists every fact, to be read: the larger model makes mistakes |
| `train` | trains a model on the dataset of the Hub | holds the `.tlm` file and its scores, next to the ones of the published file |

```sh
gh workflow run jobs.yml -f project=flipper-llm -f job=generate -f targets=NFC,RFID
gh workflow run jobs.yml -f project=flipper-llm -f job=train -f targets="GPIO,WiFi Board"
```

`projects/flipper-llm/jobs/subjects.toml` says which pages each model reads.

The same code runs on a computer, and publishes nothing without `--publish`. In
`projects/flipper-llm/jobs/`:

```sh
uv run evaluate.py GPIO
uv run train.py GPIO --output build
# With a server like llama-server on port 8000.
uv run generate.py U2F --output build/dataset
# The Space, on http://127.0.0.1:7860. MODELS is a directory of .tlm files, the Hub by default.
MODELS=build uv run ../space/app.py
```

The tests of the Space are with the ones of the jobs, whose code they compare it with.

## Add a project

1. Write the card of each repository in `projects/<project>/<repository>/README.md`.
2. Declare each one in `infra/configs/production/config.yaml`:

   ```yaml
   my-project/model:
     type: model # or dataset, or space, which needs an sdk
     name: my-project
   ```

3. Give the project a component in `multicz.toml`, and add it to the `depends_on` of
   `hub-production`.
4. Put its code in `projects/<project>/jobs/`, a uv project whose `make test` the checks run, with
   its `jobs.toml`, and add the project to the choices of `.github/workflows/jobs.yml`.

`make test` fails when one of the first three is missing, or when a model or a dataset is in the
repository.

## Set up GitHub

The repository must be public, or on a plan that has rulesets and required reviewers for private
ones.

1. Create the environments and the protections:

   ```sh
   scripts/apply-environments.sh
   scripts/apply-rulesets.sh
   ```

2. Create the label that signs the commits of a pull request:

   ```sh
   gh label create resign --description "Sign the commits of this pull request"
   ```

3. Add the secrets:

   | Secret | Where | What it is |
   | --- | --- | --- |
   | `GH_PAT` | the repository | a personal access token that can write contents, pull requests and issues |
   | `GPG_PRIVATE_KEY`, `GPG_PASSPHRASE` | the repository | the key that signs the commits of the pipelines |
   | `HF_TOKEN` | `hub-production-plan` | a token of the Hub that can read the repositories |
   | `HF_TOKEN` | `hub-production-apply` | a token of the Hub that can write to the repositories of the namespace |
   | `HF_TOKEN` | `hub-jobs` | a token of the Hub that can start jobs, and open pull requests on the repositories of the projects. The job gets it |

   The ones of the bucket of the state, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in
   `hub-production-plan` (read) and `hub-production-apply` (read and write), are not set here:
   `infra/scripts/push-secrets.sh` of [`vps`](https://github.com/goabonga/vps) writes them, from
   the accesses that its bootstrap creates.

4. Push `main`, which starts the pipeline, and the branch of the deployments, at the first commit for
   the first deployment to be a pull request:

   ```sh
   git push --atomic origin main "$(git rev-list --max-parents=0 main):refs/heads/hub/production"
   gh repo edit --default-branch main
   ```

## Development

Requires [uv](https://docs.astral.sh/uv/), `make`, `shellcheck`,
[OpenTofu](https://opentofu.org/) and [Terragrunt](https://terragrunt.gruntwork.io/).

```sh
make install
make lint typecheck test shellcheck workflows
make -C infra fmt-check test
make -C projects/flipper-llm/jobs test
make -C projects/moe-ablation/lab test
```

`make help` lists the targets. None of them needs a token, nor reaches the Hub.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the commits, and [SECURITY.md](SECURITY.md) to report a
vulnerability.

## License

The code of this repository is under the [MIT license](LICENSE). Each project is under the license
that its cards give.
