# Sources

The published site is the repository root (served by GitHub Pages as is). Each project keeps its sources in its own folder here, so
one blog serves every project.

## quantforge-notes/

The generator and the Markdown of posts 01-10 (English and Vietnamese) of the QuantForge notes, moved here from `QuantForge/blog/`
on 2026-12-09.

**It is behind the published site.** Post 11, the layout of 2026-12-07 (sticky header, stat tiles, wide / narrow switch) and the
regenerated docs exist only as the HTML at the root of this repository. Running `build.py` and copying its output over the root would
remove them. Port those changes into the generator first, or keep editing the HTML.

```bash
pip install markdown
QUANTFORGE_DIR=~/QuantForge python _source/quantforge-notes/build.py     # writes _source/quantforge-notes/site/ (not the root)
```
