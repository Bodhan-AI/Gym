# MathVDiagram renderer image

The model's code (TikZ, SVG or Python) is compiled inside this image, never on the Gym host. The server does not
start containers: it runs `renderer.py` in fresh Linux namespaces over the image **unpacked to a plain directory**
(`sandbox.py`, `sandbox_enter.sh`). The host needs only `unshare` and unprivileged user namespaces, so it works on
nodes without Docker or enroot.

Contents (pinned):

| What | Version |
| --- | --- |
| Base | `python:3.13-slim-bookworm@sha256:1cbf5090b131eace73aff87e4e5d3d27900ee5ffbe8d61fa2ede4bd6e231c7cf` |
| TeX | `texlive-full=2022.20230122-3` (all of TeX Live 2022, Debian bookworm), with pdflatex |
| PDF to PNG | `poppler-utils=22.12.0-2+deb12u3` (pdftoppm) |
| SVG | `libcairo2=1.16.0-7`, CairoSVG 2.9.1 |
| Python libraries | [requirements.txt](requirements.txt): the MathVDiagram authors' list minus torch (numpy, matplotlib, scipy, sympy, networkx, shapely, seaborn, pandas, pillow) plus CairoSVG |
| Everything installed | [dpkg-manifest.txt](dpkg-manifest.txt) |

Both builds run `renderer.py --check` (one known-good answer per compiler) and fail if it fails. The server runs the
same check in the sandbox when it starts.

## Build

On a host with enroot (no Docker needed), about 25 minutes, 3.8 GB download:

```bash
resources_servers/mathvdiagram/sandbox_image/build_enroot.sh /shared/path/mathvdiagram-renderer
export MATHVDIAGRAM_RENDERER_ROOTFS=/shared/path/mathvdiagram-renderer/mathvdiagram-render-rootfs
```

With Docker, build the [Dockerfile](Dockerfile) and unpack the image filesystem:

```bash
docker build -t mathvdiagram-render:1 -f resources_servers/mathvdiagram/sandbox_image/Dockerfile resources_servers/mathvdiagram
mkdir rootfs && docker export "$(docker create mathvdiagram-render:1)" | tar -x -C rootfs
```

Put the directory on storage every evaluation node can read (it is mounted read-only in the sandbox). It is about
4.7 GB and 420,000 files.

## Isolation

Each render gets fresh user, mount, network and PID namespaces:

- the image is bind-mounted read-only; `/dev` holds only `null`, `zero`, `full`, `random`, `urandom`; `/tmp` and
  `/workspace` are private tmpfs mounts of at most `workspace_size_mib` (2 GiB) each;
- no network interface is up;
- host files outside the image are not visible (`chroot`);
- every capability is dropped and `no_new_privs` is set before the renderer starts, so the mounts cannot be changed;
- each compiler process has an address-space limit (`memory_limit_gib`, 8 GiB) and a time limit, and is killed with
  its whole process group when the time is up; when the sandbox exits, the kernel kills anything left in it;
- only `result.json` and `output.png` come back to the host, as regular files (symbolic links are refused).

The candidate program runs as the same (namespace) user as `renderer.py`, so a program written to do so could
overwrite `result.json`. The host trusts only a decodable `output.png` and decodes it again before scoring; this
protects the host, not the score, against an answer built to subvert the renderer.
