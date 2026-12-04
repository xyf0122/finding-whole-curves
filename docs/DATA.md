# Data

Every file under `data/results/` is a table behind a number or a figure of the paper. Files are CSV (UTF-8); files larger than 5 MB are gzip-compressed. Rates are fractions unless the column says otherwise. Lengths are metres unless the name says otherwise.

| File | Content | Paper exhibit | Rows | Columns |
|---|---|---|---|---|
| `cohorts.json` | Counties of the unseen and development groups, by state | Fig. 2a | 2 lists | unseen, development |
| `counties.csv` | Group of each of the 286 counties | Fig. 2a; graphical abstract | 286 | state, county, cohort |
| `county_groups.csv.gz` | Detection, precision, false marks and strict precision pooled by state for each group of counties | Tables C.1, E.2 | 34,629 | cohort, state, footprint, metric, rule, population, tier, lambda_bin, method, value, ci_low, ci_high, numerator, denominator, unit, county_n, bootstrap_replicates, tangent_miles, tangent_km |
| `crossing_tolerance.csv` | Credit and precision counts as the crossing tolerance grows, by state and group of counties | Table 3 | 4,200 | state, cohort, method, tier, tolerance, population, marks, matched_marks, marked_m, correct_m, tangent_marks, tangent_km, surveyed_marks, surveyed_hits, denied, majority_marks, majority_hits, references, credit, credit_and_covered, counties, credit_rate, survey_precision, credit_and_covered_rate |
| `crossing_tolerance_by_county.csv.gz` | The crossing-tolerance counts for each county | Table 3 (county detail) | 80,080 | state, county, cohort, method, tier, tolerance, population, marks, matched_marks, marked_m, correct_m, tangent_marks, tangent_km, surveyed_marks, surveyed_hits, denied, majority_marks, majority_hits, references, credit, credit_and_covered, counties, credit_rate, survey_precision, credit_and_covered_rate |
| `crossing_tolerance_paired.csv` | Ours minus each benchmark at each crossing tolerance, with paired intervals | Fig. 4c | 7,560 | state, cohort, tolerance, population, ours_method, ours_tier, comparator_method, comparator_tier, metric, counties, references, ours, comparator, difference, ci_low, ci_high, valid_bootstrap_draws, bootstrap_draws, ours_numerator, ours_denominator, comparator_numerator, comparator_denominator |
| `crossing_tolerance_summary.csv` | First tolerance at which the interval of ours minus ROCA includes zero | Section 6 | 24 | state, cohort, population, counties, references, first_in_list, first_chord_family, first_meter_family, listed_order, physical_order_qualification |
| `czech_layers.csv` | Lineage, noise scale and road statuses of the two Czech layers under both map checks | Appendix D.2 | 4 | split, entry_point, layer_lineage, noise_h_m, median_chord_m, dense_triggered, roads, route_lineages, statuses, length_km_by_status, grids_found, grids_immaterial, grids_immaterial_by_route_clause, grids_immaterial_by_layer_clause, grid_step_m |
| `czech_roads.csv` | Measures of every method on the two Czech files, before and after the repair of the map check | Table E.3; Fig. 4d | 34 | split, method, tier, status_scope, roads, expert_curves, signed_expert_curves, zero_net_turn_curves, vertices, vertex_correct, touch_same, covered_half, marks, matched_marks, tangent_marks, tangent_km, credit_1h, credit_3h, denied_1h, denied_3h, touch_same_rate, covered_half_rate, vertex_agreement, mark_precision, tangent_marks_per_km, credit_1h_rate, credit_3h_rate |
| `czech_roads_by_road.csv` | The same measures for each Czech road, with its status and grid verdict | Fig. 4d | 208 | split, method, tier, road, route_status, lineage_class, grid_step_m, grid_material, grid_clause, grid_ratio, roads, expert_curves, signed_expert_curves, zero_net_turn_curves, vertices, vertex_correct, touch_same, covered_half, marks, matched_marks, tangent_marks, tangent_km, credit_1h, credit_3h, denied_1h, denied_3h, touch_same_rate, covered_half_rate, vertex_agreement, mark_precision, tangent_marks_per_km, credit_1h_rate, credit_3h_rate |
| `czech_roads_paired.csv` | Ours minus each other method on the Czech files, with paired road-cluster intervals | Appendix E | 252 | split, ours_method, ours_tier, comparator_method, comparator_tier, metric, roads, expert_curves, signed_expert_curves, ours, comparator, difference, ci_low, ci_high, valid_bootstrap_draws, bootstrap_draws, ours_numerator, ours_denominator, comparator_numerator, comparator_denominator |
| `denied_mark_cases.csv` | One row per denied case in the unseen Kentucky and Pennsylvania counties, with the overrun past the reversal | Fig. 4b | 6,932 | state, county, method, veto_class, overrun_m, overrun_chords |
| `denied_marks.csv` | Reference curves that lose credit to the crossing rule, by class | Fig. 4b | 139 | cohort, state, method, tier, population, veto_class, cases, references, county_n, overrun_m_q25, overrun_m_median, overrun_m_q75, overrun_m_n, overrun_chords_q25, overrun_chords_median, overrun_chords_q75, overrun_chords_n, neighbour_lambda_q25, neighbour_lambda_median, neighbour_lambda_q75, neighbour_lambda_n, neighbour_delta_degrees_q25, neighbour_delta_degrees_median, neighbour_delta_degrees_q75, neighbour_delta_degrees_n, neighbour_radius_q25, neighbour_radius_median, neighbour_radius_q75, neighbour_radius_n, neighbour_K_q25, neighbour_K_median, neighbour_K_q75, neighbour_K_n |
| `detection_steps.csv` | Touched, credited and covered reference curves by state and group of counties | Tables B.3, C.1, E.2 | 13,536 | cohort, state, footprint, metric, rule, population, tier, method, value, ci_low, ci_high, numerator, denominator, unit, county_n, bootstrap_replicates, unknown_sign_references |
| `figure_2_czech_roads.csv` | Outline of the 20 Czech test roads, simplified to 5 m for display (S-JTSK, EPSG:5514) | Fig. 2a | 537 | id, x, y |
| `figure_d1_excerpt_info.csv` | Counts for the excerpts of Fig. D.1 | Fig. D.1a-d | 4 | panel, route, road, start_m, end_m, length_ft, median_chord_ft, vertices, refs, refs_marked, confirmed, potential, marks_on_refs, frozen, repaired |
| `figure_d1_excerpts.csv` | Road excerpts drawn in Fig. D.1: vertices, reference curves and marks in local metres | Fig. D.1a-d; graphical abstract | 1,239 | panel, kind, gid, order, x, y, nx, ny, sign, tier |
| `graphical_abstract_network.csv` | Roads and marks of three unseen counties in local metres | Graphical abstract | 43,490 | county, kind, gid, tier, order, x, y |
| `graphical_abstract_network_info.csv` | Counts for the three counties of the graphical abstract | Graphical abstract | 3 | county, roads, miles, vertices, confirmed, potential |
| `paired_counts.csv` | Paired counts of reference curves (both, ours only, other only, neither) with the paired difference | Fig. 3c | 5,152 | cohort, state, footprint, population, metric, method, tier, comparator, comparator_tier, references, both, ours_only, other_only, neither, value, method_value, comparator_value, ci_low, ci_high, county_n, bootstrap_replicates, unit |
| `paired_counts_by_county.csv` | The same paired counts for each unseen county | Fig. 3f | 32,964 | cohort, state, county, footprint, population, method, tier, comparator, comparator_tier, metric, references, both, ours_only, other_only, neither, numerator, denominator, empty_population |
| `roca_label_sources.csv` | ROCA with labels of the same state against ROCA without labels of the target state | Fig. 4a | 8,146 | cohort, state, footprint, metric, rule, population, tier, lambda_bin, method, value, ci_low, ci_high, numerator, denominator, unit, county_n, bootstrap_replicates, tangent_miles, tangent_km, row_type, unknown_sign_references, references, touched_references, k_sum, touched_k_sum, touched_k_under_half, reference_m, covered_m, mean_k, mean_k_touched, share_touched_k_under_half, marks, survey_marks, touching_marks, no_touch_marks, truth_available, x1_length_m, x1_outside_m, x1, share_x1_over_half, median_outside_m, x3_share_over_half, x3_median_straight_m, x3_share_net_lt5deg, corner_outside, x3_truth_agreement_n, x3_truth_agreement, x3_truth_agreement_survey_n, x3_truth_agreement_survey, county, surveyed_marks, comparator, comparator_tier, both, ours_only, other_only, neither, method_value, comparator_value |
| `rounding.csv` | Marks and grid verdicts on layers whose coordinates were rounded to 1 mm, 1 cm, 0.1 m and 1 m | Figs. 4e, D.1e | 185 | fixture, kind, version, routes, layers, median_chord_m, identical_unrounded, marks, frozen_marks, matched, matched_share, count_difference, within_target, registered_level, layer_lineage, dense_triggered, routes_with_grid, grid_immaterial, grid_immaterial_by_route_clause, grid_immaterial_by_layer_clause, grid_material, grid_ratio_median, processed_S, processed_empirical, abstained, abstained_km, abstention_reasons, every_route_has_status, every_abstention_has_reason, warning_fired, statuses_complete |
| `runtime.csv` | Run time of each method on one unseen county per state, three single-thread runs | Table C.2 | 24 | state, county, method, seconds, median_seconds, input_km, input_vertices, seconds_per_km, seconds_per_10000_vertices, threads |
| `simulated_roads.csv` | Curves found, marks and false marks of every method on the two simulated panels, by vertex sampling | Tables 1a, B.2; Fig. 3a | 370 | panel, scenario, method, tier, fixtures, reference_n, detected_n, detection, marks, false_marks, tangent_km, false_marks_per_km, coverage_curves, mean_coverage |
| `unseen_counties.csv` | Pooled measures on the 123 unseen counties by state, with the registered paired differences and intervals | Tables 1b, 2, B.3; Figs. 3, 4 | 7,358 | state, footprint, metric, rule, population, tier, lambda_bin, method, value, ci_low, ci_high, numerator, denominator, unit, county_n, bootstrap_replicates, row_type, tangent_miles, tangent_km, comparator, comparator_tier, references, both, ours_only, other_only, neither, method_value, comparator_value, comparator_numerator, comparator_denominator |
| `us_road_statuses.csv` | Roads and length by status for each county, each state and all 286 counties | Fig. D.1f; graphical abstract | 667 | scope, state, county, status, lineage_class, routes, length_km, route_share, length_share |

## Columns

| Column | Meaning and unit |
|---|---|
| state | IA, KY or PA |
| cohort | group of counties: unseen (123), earlier_confirmatory, earlier_held_out and earlier_descriptive (163 scored before registration), all_counties |
| method | default, strict, screening (our presets); AiTsai, ROCA, ROCA-CZ, ROCA-xstate, Bejleri, curvefinder and their tuned variants; ours_default on simulated roads; repaired (ours after the repair of the map check) |
| tier | curve = confirmed tier; combined = confirmed and potential tiers |
| population | all, map-visible, safety R<=600 (m, with deflection at least 10 degrees), safety R<=300 |
| metric | detection or credit_c1v (credit), covered_half, credit_and_covered, survey_touch_precision (precision), strict_precision, false_marks_per_mile, false_marks_per_km |
| rule | a = any overlap; c1_visible = same direction, with the one-chord crossing rule on map-visible opposite curves (registered); coverage = share of the curve under same-direction marks |
| value, ci_low, ci_high | rate as a fraction (or marks per mile or km) with the 95 % interval of 2,000 county bootstrap draws |
| numerator, denominator, references | counts behind a rate |
| county_n | counties pooled |
| tangent_miles, tangent_km | surveyed straight road used for false marks |
| lambda_bin | map-visibility evidence of the reference curves, in bins |
| comparator, method_value, comparator_value | paired comparison: the other method and the two pooled rates |
| both, ours_only, other_only, neither | paired counts of reference curves |
| scenario | vertex sampling of simulated roads: uniform5, uniform10, uniform20, uniform30 (metres) or clustered |
| detected_n, reference_n | curves found and curves present |
| tolerance | crossing tolerance: 1h to 3h in median chords, 25m, 50m, or sign_only (no denial) |
| split | Czech file: test or training |
| status, route_status | processed_S (statistical path), processed_empirical (empirical path) or abstained:<reason> (not processed) |
| version | rounding of the coordinates: repaired (unrounded), 1mm, 1cm, 0.1m, 1m |
| grid_step_m | coordinate step found on a road, metres |
| x, y | metres in a local frame, or in the stated coordinate system |
| seconds, median_seconds | run time in seconds |

## Demonstration

`demo/Snohomish.csv` and `demo/Snohomish.gpkg` hold our marks for Snohomish County, Washington (one row per mark; `demo/Snohomish.fields.json` describes every field with its unit). `demo/index.html` is the map page built from them.
