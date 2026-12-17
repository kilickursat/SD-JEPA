# Predicting a hidden section before and after drilling

## Scope

Keep all prior reserved outcomes out of development. Use the same KoreaGeoTechDB development projects and corridor masks as Phase 4. Audit a separate transfer source from the Norwegian Geological Survey, NADAG, in a fixed southeastern Norway rectangle. Obtain only publicly available data under the Norwegian Licence for Open Government Data. Read the service schema, project references, quality codes, geometry and eligibility counts before using any external outcomes. Lock forecasts before scoring. This is an exploratory test of transfer across national databases. No real tunnel alignment, common vertical datum across countries or field validation is assumed. Use reported depth below each collar.

## Candidate design

Use local spatial context and a joint probability model over a geometry-selected new hole and neighboring hidden holes. Compute the distribution before revealing the new observation, then update it with the new rock depth only. Reuse identical scored holes, with no retraining. Compare against direct supervision, IDW and ordinary kriging. Keep the same information for every method. Predict optional material categories as auxiliary outputs only where harmonized. Consider a missing encounter as a lower bound only if termination and complete recorded layers support it. Do not assign zero to a missing encounter.

A candidate external project must have at least one confirmed supporting observation and enough distinct interior positions for one new observation and at least one other test. Keep one gap per project. Use principal axes from geometry for virtual alignments and retain buffer exclusions. Exclude unconfirmed interpretations. Record the actual API responses, owner attribution, limitations of the depth field, support, exclusions, distances and outcomes separately. A separate detailed design will freeze evaluation before fitting. No sample-derived engineering risk tolerance is assumed.
