# Releases and versioned citations

`main` is the public framework branch. Merge focused framework changes after the [simulation checks](../.github/workflows/tests.yml) pass. Keep research campaigns and their result files in a separate private repository. Prepare public releases from reviewed commits on `main`.

1. Choose a [semantic version](https://semver.org/), such as `0.10.0`. Use patch releases for compatible fixes and minor releases for new capabilities while the API is maturing. Describe changes to stimulation settings, units, or defaults in the release notes.
2. In the release preparation commit, move the Unreleased entries in the [changelog](../CHANGELOG.md) into a section with the release version and date. Add the selected `version` and `date-released` to [`CITATION.cff`](../CITATION.cff). Once CI passes on `main`, create an annotated tag such as `v0.10.0` at that commit and publish its GitHub Release. Keep tags fixed and ship corrections as a new version.
3. In a paper, cite the exact software version using its release URL or its version-specific DOI. A Git commit SHA pins development builds that precede a release. The [framework preprint](https://doi.org/10.21203/rs.3.rs-7958165/v1) has its own citation. If a software DOI is useful, archive the tagged public release with [Zenodo](https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content) and add that release's DOI to the release notes.

For reproducibility, record the software version or commit, dependency versions, circuit configuration, integration step, MPI rank count, random seeds, and the stimulation mode and units used.
