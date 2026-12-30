# Data sources and cohort construction

## Clinical records

The Canadian phase II trial of intermittent androgen suppression is described by Bruchovsky et al. in [Cancer (2006)](https://doi.org/10.1002/cncr.21989) and [Cancer (2007)](https://doi.org/10.1002/cncr.22464). The [clinical research archive](https://www.nicholasbruchovsky.com/clinicalResearch.html) distributes the longitudinal records through the [Tanaka et al. collaboration](https://doi.org/10.1098/rsta.2010.0221).

| Input | Study specification |
| --- | --- |
| [Clinical ZIP](https://www.nicholasbruchovsky.com/dataTanaka.zip) | `dataTanaka.zip`, 91,538 bytes |
| SHA-256 | `845683954e99253ddf68e488a48223e89c19247a92aec27daa79130d8f46904f` |
| Archive subset | `dataTanaka/Bruchovsky_et_al/patient*.txt` |
| [Identifier column](data/phan_table_s3_ids.csv) | 71 trial identifiers from Phan et al., Supplementary Table S3 |
| Identifier file SHA-256 | `060831c8fc9311a3b7c1905e17c641c2b49426d8766a46b9530ce33511dad479` |

The archive is retrieved directly from the provider. The analysis uses the file hash to identify the study input because the archive lacks a release number. The original access date and a separate redistribution licence for the clinical files have not been established. The ZIP, raw clinical records and observation-level tables are excluded from this distribution.

## Cohort definition

The identifier list follows the preprint by Tin Phan, Heyrim Cho, Kyle Nguyen, Jeffrey West, Clay Prater, Puni Jeyasingh, Elizabeth Duke, Kevin Flores, Alan H. Bryce, Alan S. Perelson and Yang Kuang, [A generalized resource-allocation growth law reveals mechanisms of differential responses to intermittent androgen deprivation therapy in prostate cancer](https://doi.org/10.64898/2026.08.25.747066), bioRxiv, version 1, 2026. Supplementary Table S3 provides the cohort identifiers. Only the identifier column was transcribed to CSV. The preprint's [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) notice pertains to the preprint. Its fitted parameters were not used in the cohort calibration.

The specified archive subset contains 72 distinct identifiers. Matching the 71 identifiers from Table S3 yields 66 records with a positive paired baseline. Identifiers 7, 8, 33, 48 and 107 have no matching record. The six other archived identifiers fall outside Table S3.

## Record processing

- Calendar days are measured relative to the first day with positive values for both testosterone and PSA.
- Same-day records are sorted by source file and row. The last treatment indicator applies from that day until the next recorded switch. ON is 1 and OFF is 0.
- Identical values within a day count once. Conflicting values within one channel on the same day are omitted for that channel. Missing measurements in one channel leave the other channel available.
- The analysis reports testosterone in nmol/L and PSA in ng/mL. The archive readme does not specify units. The offsets 0.3 and 0.1 belong to the logarithmic loss and do not represent assay detection limits.

[Record processing](src/six66_audit.py) and [manifest generation](src/six66_manifest.py) produce local inclusion, source and observation tables. `python reproduce.py prepare` checks the archive hash, missing identifiers, cohort size, measurement counts and the canonical event table. A changed source archive stops the calculation before data extraction.
