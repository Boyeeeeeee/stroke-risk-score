# EDA and data-quality audit

## Audit

- rows: 5110
- duplicate_ids: 0
- strokes: 249
- stroke_rate_%: 4.87
- bmi_missing: 201
- stroke_rate_bmi_missing_%: 19.9
- stroke_rate_bmi_present_%: 4.3
- bmi_over_60: 13
- smoking_unknown: 1544
- smoking_unknown_under_18: 682
- gender_other: 1
- patients_under_18: 856
- strokes_under_18: 2
- strokes_under_40: 8
- non_integer_ages: 115

## Stroke rate by hypertension

|   hypertension |    n |   strokes |   rate_% |
|---------------:|-----:|----------:|---------:|
|              0 | 4612 |       183 |      4   |
|              1 |  498 |        66 |     13.3 |

## Stroke rate by heart_disease

|   heart_disease |    n |   strokes |   rate_% |
|----------------:|-----:|----------:|---------:|
|               0 | 4834 |       202 |      4.2 |
|               1 |  276 |        47 |     17   |

## Stroke rate by gender

| gender   |    n |   strokes |   rate_% |
|:---------|-----:|----------:|---------:|
| Female   | 2994 |       141 |      4.7 |
| Male     | 2115 |       108 |      5.1 |
| Other    |    1 |         0 |      0   |

## Stroke rate by ever_married

| ever_married   |    n |   strokes |   rate_% |
|:---------------|-----:|----------:|---------:|
| No             | 1757 |        29 |      1.7 |
| Yes            | 3353 |       220 |      6.6 |

## Stroke rate by work_type

| work_type     |    n |   strokes |   rate_% |
|:--------------|-----:|----------:|---------:|
| Govt_job      |  657 |        33 |      5   |
| Never_worked  |   22 |         0 |      0   |
| Private       | 2925 |       149 |      5.1 |
| Self-employed |  819 |        65 |      7.9 |
| children      |  687 |         2 |      0.3 |

## Stroke rate by Residence_type

| Residence_type   |    n |   strokes |   rate_% |
|:-----------------|-----:|----------:|---------:|
| Rural            | 2514 |       114 |      4.5 |
| Urban            | 2596 |       135 |      5.2 |

## Stroke rate by smoking_status

| smoking_status   |    n |   strokes |   rate_% |
|:-----------------|-----:|----------:|---------:|
| Unknown          | 1544 |        47 |      3   |
| formerly smoked  |  885 |        70 |      7.9 |
| never smoked     | 1892 |        90 |      4.8 |
| smokes           |  789 |        42 |      5.3 |