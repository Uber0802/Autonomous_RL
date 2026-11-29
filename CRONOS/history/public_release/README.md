# Producing the public tree

The public repository is <https://github.com/EmbodiedAI-NTU/CRONOS>: the project
page (`index.html`, `.nojekyll`, `Teaser.png`, `cronos_viz/`, `figures/`) plus the
code. The code is exported from the `code_refactoring` branch of the internal
repository; nothing is edited by hand on the public side.

| File | Role |
|---|---|
| `internal_paths.txt` | paths of this branch that are not public |
| `public.gitignore` | the public `.gitignore` |
| `README_header.md` | replaces the first heading of `README.md` (paper title, teaser, website link) |
| `export_public.py` | writes the public tree to a directory and checks it |

## Steps

```bash
# 1. export the committed state of this branch (fails if a check does not pass)
cd CRONOS
python history/public_release/export_public.py /tmp/cronos_public

# 2. replace the code in a clone of the public repository; the page files stay
git clone https://github.com/EmbodiedAI-NTU/CRONOS.git /tmp/cronos_repo
cd /tmp/cronos_repo
git rm -r -q --ignore-unmatch CRONOS ManiSkill SimplerEnv SpatialVLA openvla .gitignore README.md
cp -a /tmp/cronos_public/. .
git add -A
git commit -m "CRONOS V<x.y>"

# 3. push with the account that owns the public repository
git push origin main
```

`git rm` before the copy is what removes a file that is no longer public.

## Before exporting

- Bump `CRONOS/version.py` and the `cronos_version` of the sample configs, and
  add the release to the README's *Version* section and to `doc/CHANGELOG.md`.
- A new internal-only file under a public directory goes into
  `internal_paths.txt`. A public file must not mention an internal one.
- `python -m unittest discover -s tests` from `CRONOS/`, here and again inside
  the exported tree.
