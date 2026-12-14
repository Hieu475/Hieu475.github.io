# Sources

The published site is the repository root (served by GitHub Pages as is). Each project keeps its sources in its own folder here, so
one blog serves every project.

## quantforge-notes/

The generator and the Markdown of the posts (English and Vietnamese). It is the only source of the published HTML: edit here,
then build. Do not edit the HTML at the root by hand.

```bash
pip install markdown
QUANTFORGE_DIR=~/QuantForge python _source/quantforge-notes/build.py --publish    # builds site/ and copies it over the root
```

The docs pages are assembled from the README, PIPELINE.md and CHANGELOG of that checkout, so build from a released branch.
