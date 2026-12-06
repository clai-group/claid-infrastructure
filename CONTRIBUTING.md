# Contributing to ClaiD

ClaiD and the TKB pipeline are released under the
[MGB Open Access License 1.0](LICENSE.md). This guide explains how that
license shapes contributions and modified versions.

## Sharing modifications back (required before redistribution)

Section 4 of the license requires that, before you share or distribute a
modified version of any code, data, or other material from this repository,
you deliver a copy of your modifications to Mass General Brigham at the
designated sharing location. For this repository, that location is:

**https://github.com/clai-group/claid-infrastructure** (open a pull request)

To meet this requirement:

1. Fork the repository and make your changes on a branch.
2. Open a pull request against `main` that contains your modifications.
   A pull request satisfies the delivery requirement whether or not it is
   merged.
3. Keep every copyright, authorship, license, and attribution notice
   intact, including `LICENSE.md` and `NOTICE`. The license does not permit
   removing or altering these notices.
4. Mark modified files, or describe the changes in your pull request, so
   readers can tell your changes from the original.

Use of the materials, including modified versions, remains limited to
non-commercial, non-revenue-generating, academic purposes. Commercial use
requires a separate license from Mass General Brigham; contact Mass General
Brigham Innovation.

## What you confirm when you contribute

Under Section 4(d) of the license, by delivering a contribution you
represent that:

- you have the legal right and authority to license the contribution as
  the license describes;
- to the best of your knowledge, the contribution contains no patient data
  or other personal data unless it has been properly de-identified under
  applicable law, including HIPAA where it applies; and
- you have preserved all applicable attributions, copyright notices, and
  third-party license terms within the contribution.

Your contribution is licensed to Mass General Brigham under Section 4(a) of
the license and, through this repository, to other recipients under the same
non-commercial terms (Section 4(b)). You keep your own right to use your
contribution (Section 4(c)).

## Data

Never commit patient-level records, identifiers, dates of service, or
small-count cells. Only aggregate, de-identified statistics belong in
`data/`. If you add third-party data, record its source, terms, and
citation in `NOTICE`.

## Questions

Licensing questions: Mass General Brigham Open Science Program Office,
OpenScience@mgb.org.
