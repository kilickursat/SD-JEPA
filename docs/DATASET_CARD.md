# KoreaGeoTechDB v1.0 · SD-JEPA audit

**Scope.** South Korean boreholes, released 2 June 2026. Source identification, integrity and aggregate QC were checked in Modal on 17 December 2026 UTC. No real-data training or final split was performed. Counts here describe records, not independent samples.

**Credit and reuse.** Choi, Heo, Ahn, Park, Jang and Kwak, [Zenodo record 19777659](https://zenodo.org/records/19777659), [source paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13830753/), [DOI](https://doi.org/10.1038/s41597-026-07719-w). The record declares open access under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve attribution, link the license and mark changes when sharing derived work. The audit adds filters, aggregate counts and checksums. No raw rows are included in the source archive.

## Provenance and field dictionary

The five CSVs match Zenodo file sizes and MD5 values. [Manifest](audit/manifest.json) records SHA-256 for each CSV and the record response. [Full audit](audit/profile.json) includes all column names, missing counts, exact QC combinations, aggregate checks, versions and SQL selection predicates. See [schema](../configs/schema.json) for the verified mapping. The parallel MySQL dump was omitted.

| Table | Rows | Key | Relationship and relevant fields |
|---|---:|---|---|
| Project | 16,373 | PJID | Project name, count and dates. Grouping only. |
| Site | 295,851 | STID | PJID references Project. STCD is an original identifier. STRE tracks site quality. |
| Layer | 1,085,452 | LID | 269,354 sites. LTOP and LBOT in m, LTYP material, USCS soil class, LRE flags. |
| SPT | 2,532,363 | SPTID | 228,676 sites. DEPTH in m, N recorded blows, PEN penetration in cm, NLIN equivalent at 30 cm, SRE flags. |
| VS | 38,231 | VSID | 4,248 sites. VTOP and VBOT in m, VS and VP velocities, VRE flags. |

All primary keys are unique and present. Child STID links have zero orphans. The Site table contains **268 rows spanning 51 unmatched PJID values**. These are excluded from project-based analysis. The SPT row count agrees with the paper's SPT QC section and differs by one from the introduction.

**Coordinates.** Table 6 identifies LONK as X and LATK as Y, both metres in EPSG:5186. The reader checks broad bounds (124–132° E, 32–40° N) after transformation, then uses EPSG:5179 for distances with always_xy. The raw LONO/LATO columns were not substituted. No vertical datum or corridor alignment was verified.

**Bedrock.** BRDPG records the first geological rock encounter in metres. BRDPV is a distinct velocity criterion. BBOT is termination depth. In the whole release, 144,411 sites have BRDPG, 151,440 lack it, and 124,927 of those have positive BBOT. Five reported depths exceed BBOT in the raw file, none in the paper-rule cohort. In the strict cohort 98,472 have observed BRDPG. The other 66,016 have a positive termination matching the deepest layer and no SR/MR/HR rock records. Treat these as possible right-censored observations. Never substitute zero or the termination depth as an observed target. Report the selection effect of using only observed BRDPG.

## Reconstructing the published count

The numeric sentinel is −999. LREC, SREC and VREC are missing exactly where their corresponding child tables have no rows (26,497, 67,175 and 291,603 sites). Where present, the recorded counts agree at every site with independently reconstructed child error counts. The counted flags are M/N/I/D for layers, M/N/U/IR for SPT, and M/N/I/D/Z/U/LH for velocity. Combined codes are semicolon-delimited.

Exclude any W site code, require layers, and reject positive error counts, allowing absent SPT or VS only if no corresponding records exist. Both implementations yield **224,965** sites, matching the paper. Requiring three literal zeros leaves 3,041. Testing only equality with W misses combined flags and yields 225,349.

The stricter pilot sensitivity below begins again with the full release. It removes E and G concerns as well as W. It excludes every site at a repeated position among eligible candidates to avoid arbitrarily selecting one. This conservative choice can reduce urban and multi-project coverage. Compare alternative grouping policies before a definitive study.

| Sequential rule | Remaining | Removed here |
|---|---:|---:|
| Raw | 295,851 | — |
| STRE exactly O or C | 229,389 | 66,462 |
| Layer record present | 227,687 | 1,702 |
| No recorded child errors | 195,790 | 31,897 |
| Known project | 195,564 | 226 |
| Coordinates in bounds | 195,564 | 0 |
| At least one pilot target | 175,888 | 19,676 |
| Exclude 5,491 repeated positions, including 4,831 across projects | 164,488 | 11,400 |

The 164,488 candidate sites span 11,507 projects. They precede any split, near-duplicate filtering or sample cap.

## SPT audit

MN fields are source-defined, thickness-weighted averages to a depth, not readings at that depth. Dropping entire sites with any SRE token IR removes 25,936 sites from the raw site pool and exactly matches all seven counts in the paper's average-N methods section. Filtering only to the target depth produced different counts. This check is separate from the published site selection.

| Field | Observed in raw file | No IR anywhere, matches paper | Strict candidates | Strict above 50 |
|---|---:|---:|---:|---:|
| MN03 | 218,992 | 196,259 | 144,217 | 23,398 |
| MN05 | 195,572 | 176,481 | 128,832 | 25,706 |
| MN10 | 143,449 | 127,715 | 92,055 | 29,130 |
| MN15 | 91,747 | 80,265 | 56,158 | 23,989 |
| MN20 | 51,294 | 43,799 | 29,350 | 14,357 |
| MN25 | 29,560 | 24,735 | 15,655 | 8,567 |
| MN30 | 16,628 | 13,425 | 8,073 | 4,687 |

Only the first five MN fields enter the proposed pilot. The strict candidate averages range from 1 to 1,500. Among 1,134,742 tests with N=50 and penetration 1–29 cm, every NLIN exceeds 50. A hard upper limit of 50 would materially distort source summaries. No claim is made that every average was reconstructed from raw tests.

Raw SPT has 5,350 missing N and 5,405 missing PEN. A total of 34,424 rows carry PR, including 3,521 with IR. Within PR, 28,726 have N=0 and 5,660 have N=50 with zero penetration. Other cases need review. The strict cohort includes 4,455 sites with PR. Separate push and refusal for depth-resolved work, predefine a sensitivity excluding PR-affected sites, and inspect extreme source means before modeling. Never interpret all flagged tests as ordinary uncensored observations.

**Limitations.** No real training, imputation, locked test, corridor analysis, lithology harmonization or external validation has taken place. These checks cannot verify field truth or generalization to deep tunnels. A subsequent pilot requires separate budget approval.
