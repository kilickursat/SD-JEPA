# A probabilistic subsurface model for bedrock

Run labels retain the original Git identifiers. Use the [commit lookup table](../public-revisions.tsv) to find the corresponding public revisions after removal of the manuscript contact address. Unlisted identifiers are unchanged.

Run **world-81db6ecfa09341** used the existing sd-jepa-geodata-ai-data Volume in qwen35-9b/main. See [analysis design](PLAN.md), [KoreaGeoTechDB audit](../DATASET_CARD.md), [reference audit](../../paper/CITATION_AUDIT.md) and [paper build](../../paper/README.md).

## Findings

South Korea supplied all fitted parameters and interval calibration. The earlier Korean geographic holdout was already used and remained excluded. The project subsequently adopted NADAG for a separate, exploratory transfer experiment. Public data with individually linked survey areas, local rock-depth observations and quality information made a distinct geographic check possible. No transfer results were used for fitting or recalibration. Flank measurements and the new center hole supply local context at prediction time.

| Cohort | Scored holes | Projects | RMSE before to after (m) | Mean project WIS before to after (m) | 90% project coverage after |
|---|---:|---:|---:|---:|---:|
| Korean development | 316 | 116 | 6.917 to 4.861 | 2.964 to 2.179 | 86.2% |
| Norwegian transfer | 928 | 213 | 7.100 to 5.071 | 3.273 to 2.190 | 80.3% |

The new observation helped SD-JEPA in 86 Korean and 156 Norwegian projects on WIS. It hurt in 30 and 57 respectively. Norwegian WIS after the update was 0.41% lower than matched supervision (97.5% paired project interval +0.06% to +0.75%) and 0.80% lower than kriging (−2.58% to +4.28%). Kriging RMSE was 5.068 m. Korean IDW WIS was 2.119 m, better than SD-JEPA. Korean one-sided project coverage was 70.6%. The Norwegian site coverage of 92.9% obscures undercoverage of whole sections. Five seeds do not measure all training uncertainty. A small improvement in one score cannot establish engineering superiority.

## Cohorts and provenance

* KoreaGeoTechDB v1.0, DOI 10.5281/zenodo.19777659, uses the development projects and exclusions in gap-825398321fa54b. Retain support and a known center plus at least one other encountered target for evaluation. Earlier 961-site results are separate. Only training uses auxiliary lower bounds from complete, contiguous non-rock terminations. The 64,271 lower-bound occurrences are across overlapping training gaps. The 57,393 gaps cover 3,018 projects. There are 53 eligible tuning and 105 calibration projects.
* The public [NADAG extended service](https://geo.ngu.no/api/features/grunnundersokelser_utvidet/collections/geotekniskborehull) was read on 17 December 2026. The geometry field contains longitude and latitude. We used EPSG:25832 for distances. The profile retained 19,290 of 20,273 quality-2 holes after removing 983 close points. Survey areas come from undersOmr.1.href. We use boretLengdeTilBerg.borlengdeTilBerg in metres, conditioned on borlengdeKvalitet equal to 2. We use the Norwegian height and reference fields only for display. The original metadata, origin strings and project links are preserved. Owner in sources.csv contains the service field opphav, which can be a delivery description.
* We selected one section per eligible survey in seeded order. Project counts refer to survey areas. Ninety have support on both flanks and 123 on one. We include only known rock encounters in the transfer sample. This excludes failed encounters and poorly documented sites. Cross-country measurement definitions and selection effects limit generalization.

## Reproduction

A fresh study requires its own authorization. For the existing experiment use the recorded artifacts. Priors were committed before reading center values and post-reveal forecasts were frozen before scoring. The freeze client timed out during log collection, but the completed run had a receipt. Subsequent readback verified that exact manifest. Forty-four tests passed before fitting and 46 before freezing. Independent verification checked 96 files, including the 30 models' archive and all stages through rendering. The PyVista archive was read back and each exported file was compared with the sealed manifest.

The controller run_world.py takes a stage name. Audit generates the unique run. Each subsequent stage takes --run, --previous and --digest from its immediate predecessor's receipt. Previous is audit or the stage name plus a hyphen and ten revision characters. The order is audit, snapshot, prepare, check, fit, freeze, score, render, verify. Use the recorded revisions for matching check and fit, and for freeze and score. The final run_pyvista.py uses the render receipt and verified site and layer hashes. Its inputs are restricted to the chosen display cases. The optional formatting step runs paper/atlas/format_pyvista.py with the PyVista export directory and a separate destination. It preserves embedded VTK payloads. Full raw inputs, scored arrays and weights remain on the Volume.

## Visualization notes

The 12 sections were selected by geometry, available heights, counts and complete targets. The main atlas starts with KR-03. Its English names are the published material groups. Original Korean log text is displayed as text with length and contact filtering. The 382 recorded intervals include 368 supplied description excerpts. USCS is the source column and can contain rock codes. Korean elevation is ELES in metres with an unverified vertical datum. ELEV and SLPE are from the source's 90 m DEM. GEOL is mapped surface geology. These fields were linked after scoring. No equivalent material logs were verified in the Norwegian extract.

PyVista uses 2×, 5× and 10× vertical scaling in the KR-01, KR-03 fence and NO-01 presentation scenes. The VTP coordinates preserve metres. X is distance along the virtual principal axis, Y is offset and Z is height. Point files place a point at the reported encounter, with separate depth arrays and NaN outside the scored subset. Log files store individual segments. Terrain files use Delaunay triangles with no edge longer than 120 m. Agreement panels connect consecutive holes within 80 m only over depths with matching material below each collar. Both limits are visualization choices. Neither ground mesh nor panel is an independent geological observation.

## Modal resources

All 13 short-lived apps stopped. A single L40S ran 30 fits in 149.612 seconds within the training function. Other steps ran on CPU. The report for these apps gave $0.11175795 including $0.08623389 for L40S, $0.01420604 CPU, $0.01128339 memory and $0.00003463 network at billing review. This is incremental app usage before any account credits and excludes independent Volume storage. The first PyVista export failed for a missing event-loop dependency. Adding nest_asyncio fixed it. Later exports added terrain and stratigraphy without retraining or rescoring.

| Stage and revision | UTC start | UTC stop | App | Reported USD |
|---|---|---|---|---:|
| audit-f746987 | 13:13:24 | 13:13:36 | ap-956a1Vq24y2Htbvi9jIHxK | 0.00017635 |
| snapshot-cef8680 | 13:14:19 | 13:15:17 | ap-3eF1tFuh46htRZ34pukcqV | 0.00226345 |
| prepare-626ab6f | 13:15:47 | 13:16:36 | ap-1mJYiPG9MKyvJbXIMCkG7q | 0.00259703 |
| check-95b93ef | 13:18:13 | 13:18:42 | ap-KgPvcjHEXy8U8Sz7KzMPBw | 0.00088112 |
| fit-95b93ef | 13:18:50 | 13:21:31 | ap-09HfP9boF8UZJhTY1l4c2S | 0.09449328 |
| freeze-32a8058 | 13:21:36 | 13:22:23 | ap-tGAt02ZHKI3b2kY4QyrlNi | 0.00152680 |
| score-32a8058 | 13:22:25 | 13:22:54 | ap-qyKqzwZRvrSp5EDyYuai1F | 0.00088113 |
| render-4f950a8 | 13:26:23 | 13:27:13 | ap-9vJEXAlTDCrXPKx7nGBq66 | 0.00211775 |
| verify-4f950a8 | 13:31:02 | 13:31:34 | ap-AWfOmuHaNkylAySjkp6uhJ | 0.00092313 |
| pyvista-a413c7d | 13:36:38 | 13:37:31 | ap-vvBU5lxX7884CmM46PErh5 | 0.00125864 |
| pyvista-c1e5cc7 | 13:37:58 | 13:38:46 | ap-AZq6ox1jWngTNI8LasUQ5d | 0.00155533 |
| pyvista-6573fc1 | 13:43:24 | 13:44:03 | ap-6GKoEHFLFFlmcIxsgkGevO | 0.00140980 |
| pyvista-66f577b | 13:48:16 | 13:49:01 | ap-x235mcKeFi7NftdUJZbO8M | 0.00167414 |
