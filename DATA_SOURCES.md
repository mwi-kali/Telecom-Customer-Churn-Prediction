# Data sources

## IBM Telco Customer Churn (`telco_customers.csv`)

| | |
|---|---|
| File | `data/telco_customers.csv`, 7,043 rows and 21 columns, 970,457 bytes with LF line endings, committed |
| Source | IBM's repository https://github.com/IBM/telco-customer-churn-on-icp4d, file `data/Telco-Customer-Churn.csv` |
| Same data elsewhere | Kaggle, `blastchar/telco-customer-churn` |
| What it is | A sample IBM made for demos. IBM's own description calls it a fictional telco that provided home phone and internet services to customers in California in one quarter. No real customer is in it |
| Terms | `Apache-2.0`, the licence of IBM's repository. The repository's README licenses the code pattern as a whole and says nothing separate about the data file. The repository is archived |
| Accessed | First on May 24, 2025. Licence and file checked again on May 25, 2025, through GitHub's API (licence `Apache-2.0`, archived) and a request for the file (HTTP 200) |
| SHA 256 | `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` |

Apache 2.0 allows redistribution with the licence, so the whole file is committed and the notebooks run offline. Every rate and dollar figure from this file describes a company IBM made up and measures no real business.

### Columns

The counts come from the first tables of the exploratory notebook.

| Column | Meaning | Use in the models |
|---|---|---|
| `customerID` | IBM's identifier, such as `7590-VHVEG` | never, an identifier only |
| `gender` | `Male` or `Female` | yes, because IBM's schema includes it |
| `SeniorCitizen` | 1 for a senior citizen (16.21% of customers), otherwise 0 | yes, because IBM's schema includes it |
| `Partner`, `Dependents` | `Yes` or `No`, whether the customer has a partner or dependents | yes |
| `tenure` | months as a customer, 0 to 72 | yes, and in `new_customer` and `avg_monthly_spend` |
| `PhoneService` | `Yes` or `No`, whether the customer has a phone line | yes |
| `MultipleLines` | `Yes`, `No` or `No phone service` | yes, and in `num_services` |
| `InternetService` | `DSL`, `Fiber optic` or `No` | yes, and with `TechSupport` in `fiber_without_support` |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | `Yes`, `No` or `No internet service`, the six internet add ons | yes, and in `num_services` |
| `Contract` | `Month-to-month`, `One year` or `Two year` | yes, and in `is_month_to_month` |
| `PaperlessBilling` | `Yes` or `No`, whether the bill comes by email | yes |
| `PaymentMethod` | `Electronic check`, `Mailed check`, `Bank transfer (automatic)` or `Credit card (automatic)` | yes, and in `auto_pay` |
| `MonthlyCharges` | the current monthly bill in USD | yes, and in `price_increase` |
| `TotalCharges` | everything billed so far in USD, stored as text and blank for the 11 customers at tenure 0 | yes, with a blank read as 0, and in `avg_monthly_spend` |
| `Churn` | `Yes` if the customer had left by the time of the snapshot, otherwise `No` | the target |

The 19 columns between the identifier and the target reach the models with seven engineered columns. `num_services` counts the six add ons plus multiple phone lines, `avg_monthly_spend` is `TotalCharges` over `tenure`, and `price_increase` is the current bill minus that average. `is_month_to_month`, `auto_pay`, `fiber_without_support` and `new_customer` (a tenure of six months or less) are flags. After scaling and one hot encoding, 52 columns reach the model. The feature engineering notebook shows that four of the seven are exact combinations of columns the model already has, and that together the seven add 0.0013 to the CV AUROC of logistic regression, with a standard error of 0.0017.

### Data audit

| Check | Value |
|---|---|
| Customers and columns | 7,043 and 21 |
| Churners | 1,869, a rate of 26.54% (95% interval 25.51% to 27.57%) |
| Blank `TotalCharges` | 11, all at tenure 0, and these are the only 11 customers at tenure 0 |
| Duplicate customer IDs | 0 |
| Rows identical to another once the ID is dropped | 22 extra copies among 42 rows |
| Levels per text column | 2 to 4 |
| Customers at tenure 1 and at tenure 72, the longest | 613 and 362 |
| Senior citizens | 16.21% |
| Correlation of `TotalCharges` with `tenure` times `MonthlyCharges` | 0.9996 |
| Customers within 5% of `tenure` times `MonthlyCharges` | 80.2% |

The 42 rows that match another row on every field but the ID all have a tenure of one month and a month to month contract, and the largest group is 18 phone only customers with no internet who stayed. With 19 descriptive columns, mostly yes or no, two customers in the first month on the same basic plan can share every value. A copying error would more likely show up across all tenures, so the rows are read as different customers and kept.

`TotalCharges` follows the current bill times the tenure so closely that the gap carries no churn signal. Customers whose total sits more than 5% below that product churned at 28.2% (699 customers), and those more than 5% above at 26.1% (681 customers), each with an interval about 3.3 points either side. The totals may have been generated from the bill with noise and no real price history, and the file alone cannot confirm that.

### What the data cannot show

The file describes a fictional company. Every pattern in it compares groups in a made up sample and shows nothing about what moves real customers.

The file is one snapshot with no dates, so churn means the customer had left by the time of the snapshot, no customer can be followed up to leaving, and no model can be validated over time. The 362 customers at exactly 72 months suggest that every tenure of six years or more was recorded as 72, which only the source system could confirm.

The file holds no campaign history, so the save rate, the offer cost and the horizon in the profit rule are assumptions. It also has no prepaid mobile customers and nobody outside a US style market.

No split here shows a cause. Tech support going with staying does not show that giving tech support away would keep anyone, and the gap between senior citizens (41.7%) and everyone else (23.6%) does not show that age drives churn.

## UCI Iranian Churn (`iranian_churn.csv`)

| | |
|---|---|
| File | `data/iranian_churn.csv`, 3,150 rows and 14 columns, 128,577 bytes with LF line endings, committed |
| Source | UCI Machine Learning Repository, dataset 563, https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset, zip at https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip |
| What it is | Customers of an Iranian telecom operator, collected at random from its database over 12 months. Every column except churn aggregates the first 9 months, and churn is the customer's state at the end of month 12. The 3 months between are the window a retention campaign would work in |
| Terms | CC BY 4.0, as the UCI page states. Redistribution is allowed with attribution |
| Citation | Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z |
| Accessed | May 25, 2025, the licence read on the UCI page and the zip downloaded the same day |
| SHA 256 | `72a4a660cba4166bab4f0c24e930d5453d1917e208c9ce2ed16b841347350dd3` |

The licence allows redistribution with the citation above, so the CSV from the zip is committed and the notebook runs offline. The customers are real, and the file holds no identifiers. The columns share nothing with IBM's, so the model on this file is a separate model and cannot check the first one.

### Columns

The notebook collapses the doubled spaces in the UCI header and renames each column to the name below.

| UCI column | Name in the notebook | Meaning | Use in the model |
|---|---|---|---|
| Call Failure | `call_failures` | failed calls over the nine months | yes, in the rule and in `failures_per_call` |
| Complains | `complained` | 1 if the customer complained, otherwise 0 | yes, and in the rule |
| Subscription Length | `subscription_months` | months as a customer | yes |
| Charge Amount | `charge_band` | an ordered spending band, with no amount | yes |
| Seconds of Use | `seconds_of_use` | total call time | yes, and in `minutes_per_call` |
| Frequency of use | `calls` | number of calls | yes, and in the three ratios |
| Frequency of SMS | `sms` | number of text messages | yes, and in `sms_share` |
| Distinct Called Numbers | `distinct_numbers` | how many different numbers were called | yes |
| Age Group | `age_group` | an age band from 1 to 5 | yes |
| Tariff Plan | `tariff_plan` | 1 for pay per use, 2 for a contract | yes |
| Status | `status` | 1 for an active line, 2 for a line marked not active | yes, and in `inactive` |
| Age | `age` | 15, 25, 30, 45 or 55, one value per age group | no, since it repeats `age_group` |
| Customer Value | `customer_value` | a value the operator computed, units not stated | yes |
| Churn | `churn` | 1 if the customer had left by month 12, otherwise 0 | the target |

The model adds four columns, minutes per call, failed calls per call, the share of messages among calls and messages, and a flag for an inactive line. Seconds of use and calls correlate at 0.95, and customer value and messages at 0.92.

### Data audit

| Check | Value |
|---|---|
| Rows and columns | 3,150 and 14 |
| Missing values | 0 |
| Exact duplicate rows | 300, dropped before the split |
| Rows that share every feature with another row | 314 |
| Rows that share all usage figures with a row of a different outcome | 14, kept |
| Customers after dropping the copies | 2,850 |
| Churners | 446, a rate of 15.65% |
| Customers who complained | 230 (8.07%), of whom 82.61% churned, against 9.77% of the 2,620 who did not |
| Churners who complained | 190 of 446 |
| Lines marked not active | 684, of whom 47.5% churned, against 5.6% of 2,166 active lines |
| Contract customers | 229, of whom 2.6% churned, against 16.8% of 2,621 on pay per use |
| Customers with zero seconds of use | 107, of whom 56 churned |
| `age` matches `age_group` one to one | yes |

| Age group | Age | Customers | Churn rate |
|---|---|---|---|
| 1 | 15 | 112 | 0.000 |
| 2 | 25 | 921 | 0.170 |
| 3 | 30 | 1,296 | 0.164 |
| 4 | 45 | 367 | 0.202 |
| 5 | 55 | 154 | 0.013 |

The UCI page says nothing about repeated rows. Left in, the 300 copies would have given 95 of the 630 test rows an exact twin among the training rows, so 15% of the test would have graded the model on customers it had already seen. The source gives no explanation, and either an export error or customers with truly identical records could produce the copies.

The median churner made 1,256.5 seconds of calls over nine months against 3,596.5 for customers who stayed, 29 calls against 64 and 11 messages against 26. Call failures and subscription length have the same median in both groups.

### What the data cannot show

The file covers one operator over one twelve month window with no calendar dates, so nothing in it can test a model on a later year or another operator.

The file has no prices or bills, so the profit rule cannot be priced on it, and the second model is judged on how many churners a fixed number of calls reaches.

Age groups 1 and 5 hardly churn, and in the test split neither has a churner, so the error rates of those groups cannot be measured.

Churners used the line far less, which fits customers who had already moved calls to another operator. The file cannot show where the calls went, and nothing in it shows that low usage causes churn.

## Looked at and not used

* KDD Cup 2009 (Orange churn), https://www.openml.org/d/1112, has real Orange customers, anonymized variables and far fewer churners than either file here, with the counts on OpenML's page. OpenML labels it "Public", and no licence text could be found on the KDD Cup page. It would serve as a test of heavy class imbalance, fetched from OpenML at run time and never committed, and it has not been added.
* Zindi Expresso Churn (Senegal and Mauritania) is real African telco data, but the competition rules forbid redistributing it or publishing it on GitHub.
* Cell2Cell (Kaggle `jpacse/datasets-for-churn-telecom`) shows its licence as unknown.
* No public, licensed customer level churn dataset for Kenya could be found.
