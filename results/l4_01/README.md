# Recorded L4 run: l4_01

Imported from the user-supplied `l4_01_results.zip`; original ZIP and notebook
remain outside this repository and were not modified. `source_manifest.json`
records the archive SHA-256 and every member's inclusion decision, size and hash.
The 52 included archive files are byte-for-byte copies, including all CSVs,
original metadata, three historical local recipes, verification report, nine
successful profiling logs and eight original PNGs. No original scores, paths,
recipe hashes, metadata or figures were rewritten. Historical `/content/...`
paths describe the original execution and are not portable defaults.

The two root-level build logs were omitted as unnecessary build/debug output.
There are no models, caches, credentials, notebooks or archives in this directory.
Future experiments go to `results/runs/`, never here.

## Reference-text redistribution review

The following ten private archive members were deliberately not imported:
`language/{pilot,final}/{B1,B2,M1,M2,M2n}_articles.jsonl`.
They contain reference news summaries and generated text. Redistribution
permission for the exact `gullnihal/mlsum_tr` repack could not be established.
The upstream [MLSUM dataset card](https://huggingface.co/datasets/reciTAL/mlsum#licensing-information)
restricts usage to non-commercial research and leaves copyright with the original
holders. This does not establish permission to redistribute these particular
JSONL files. Review with the dataset/rightsholders before any public inclusion.
Generated text is withheld together with references, not asserted to share a
particular license. The numeric results and run metadata are retained.

## What is reproducible without JSONL?

- All eight figures can be redrawn from the preserved analysis CSVs with
  `analyze_language.py figures` or the terminal pipeline's `--analysis-only` mode.
  These commands neither load models nor access datasets/GPU. They reuse the
  saved bootstrap intervals; they do not recompute them or verify article alignment.
- Convergence and recorded search cost can be recalculated from the existing
  repository search CSV/text logs. Efficiency means and sample SD can be
  recalculated from these recorded profiling CSVs and metadata. Historical parent
  paths are compared as recorded strings, not opened as checkpoints.
- Recomputing corpus chrF++, paired bootstrap intervals or validating article
  index/reference alignment requires the private final JSONL files. Supply them
  from the original ZIP into a **private working copy** of `language/final/`,
  together with the unchanged final metadata and CSV. Then run `compare` against
  that private directory. Do not add those JSONL files to Git without review.
- Regenerating outputs with models requires explicit preparation and the full
  experiment pipeline. It is a new experiment; bitwise reproduction across
  devices/package revisions is not guaranteed. No missing texts are synthesized.

The old `results/analysis/` directory and existing benchmark/search results are
not part of this import and have been preserved separately.
