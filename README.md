# Marketing experiment lab

Three emails, 64,000 customers, one question: who should get which email next time?

This project analyses the public [Hillstrom email experiment](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), in which customers were randomly sent a men's email, a women's email or nothing. It measures what the emails did, groups the customers, tests whether choosing an email per customer is worth it, and puts the results behind a LangGraph agent that answers questions in plain English.

## What the data says

| Email | Visit rate | Lift over no email | 95% interval | Extra spend per customer |
| --- | --- | --- | --- | --- |
| None | 10.6% | | | |
| Men's | 18.3% | +7.7 points | 7.0 to 8.3 | $0.77 |
| Women's | 15.1% | +4.5 points | 3.9 to 5.2 | $0.42 |

1. **Both emails worked.** Visits, purchases and spend all rose, and all six results stay significant after Holm's correction for running several tests.
2. **The women's email has one group it did not visibly move.** Existing customers who had only bought men's products (segment S3, 14,684 people) show a lift of 0.6 points, with an interval from -0.8 to 1.9.
3. **Choosing an email per customer did not clearly beat sending everyone the men's email.** On 32,000 customers held back from training, the model gained 0.19 points, with an interval from -0.26 to 0.67. A simple rule based on past purchases gained 0.36 points (-0.36 to 1.12). Spend tells the same story: $0.07 more per customer for the model (-$0.07 to $0.22) and $0.09 for the rule (-$0.15 to $0.35).

**Recommendation:** send everyone the men's email next time. It is the strongest single choice, and nothing more complicated has earned its cost yet. The women's email should skip customers who have only bought men's products. The simple rule looks promising but unproven, so give it a random share of the next campaign and compare it with the men's email.

Every number is in [results/results.json](results/results.json).

## Segments

K-means on five facts known before the campaign.

| Segment | Customers | Past-year spend | Who they are |
| --- | --- | --- | --- |
| S1 | 9,799 | $660 | Recent, high-spending, mostly buy both ranges |
| S2 | 15,737 | $181 | Existing customers, women's range |
| S3 | 14,684 | $172 | Existing customers, men's range only |
| S4 | 11,883 | $154 | New customers, men's range only |
| S5 | 11,897 | $153 | New customers, women's range |

Five segments were chosen because they are easy to describe and each is large enough to test. Silhouette scores hardly separate the options (0.34 for five, 0.35 for eight), so this is a judgement, not a fact in the data.

Six groups were tried too. The sixth splits existing women's-range customers into recent (3 months) and lapsed (9 months) buyers. Both emails work on both halves, so the campaign decision would not change, and the grouping is less steady: two random starts agree at 0.74, against 1.0 for five.

## The agent

```mermaid
flowchart LR
  Q[Question] --> M[Model]
  M -->|needs data| T[Tools]
  T --> M
  M -->|has an answer| C{Every number<br>from a tool?}
  C -->|yes| A[Answer]
  C -->|no, first time| M
  C -->|no, second time| R[No answer]
```

- **Tools:** the A/B test, the segment profiles, the targeting result and a read-only SQL query.
- **Number check:** plain code, not another model, compares each number in the answer with what the tools returned. It catches invented numbers. It cannot catch a real number used in the wrong sentence.
- **SQL safety:** one SELECT only, with file and network access turned off, and at most 50 rows.
- **Evaluation:** [15 questions](evals/questions.json), 4 of which should be refused. Each is scored on the tool used, the numbers and the refusal.

### Evaluation results

Three runs on GitHub Actions, 29 December 2026, model `gemini-3.1-flash-lite`.

| Run | Passed | Correct refusals |
| --- | --- | --- |
| 1 | 13/15 | 4/4 |
| 2 (same agent) | 13/15 | 4/4 |
| 3 (after the changes below) | 14/15 | 4/4 |

The two misses in runs 1 and 2 were faults in the test, not in the answers. One question accepted only the segment tool when SQL gave the same figure, and one did not say whether it meant visits or spend. Both were corrected before run 3, so its score is not directly comparable.

Reading the answers also showed a real mistake that the test had missed: a lift of 7.66 percentage points was written as "7.66%". The prompt now covers this, and the test checks for it.

The miss that remains: asked whether the targeting model brings more visits, the agent gives the right conclusion and interval but leaves out the estimated gain of 0.19 points. Fifteen questions is a small set, so treat the score as a check, not a benchmark.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # 19 tests, no key needed
python -m lab.report         # downloads the data and rebuilds results/results.json
```

The agent needs a Gemini key:

```bash
export GOOGLE_API_KEY=your-key
python -m lab.agent "Did the women's email work for segment S3?"
python -m evals.run
```

## Limits

- One retailer and one two-week window, published in 2008. The results describe that campaign, not marketing in general.
- The targeting model is trained on visits. Spend is only checked afterwards, and the data has no costs, so profit is unknown.
- Segment results are for exploring. They were not planned before the experiment.
