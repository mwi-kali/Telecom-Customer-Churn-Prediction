# Telecom Customer Churn Prediction

The notebooks fit churn models to IBM's Telco customer list, test whether any model beats logistic regression and a rule on contract and tenure by more than the noise, price a retention campaign against the contact threshold, reproduce the leak that inflated the 2025 validation scores, explain the scores of example customers and fit a second model on real customers of an Iranian operator. IBM's list describes a fictional company, so every rate and dollar figure drawn from it belongs to a made up business. The Iranian notebook runs the same method on real customers.

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)

## The question

The project asks which customers a retention team with a fixed budget should call, and what the campaign should earn. Who leaves, and does tenure still matter once the contract is known? Do engineered features add anything to a model that already has the raw columns? Does a more complex model beat logistic regression by more than one standard error, and can its probabilities be multiplied by money? How many customers should a campaign call, and how much of the profit survives a wrong save rate? How far did oversampling with SMOTE before cross validation inflate the 2025 scores? On real customers, does a model reach the churners a complaint list misses? A campaign calls a customer when the churn probability times a 25% save rate times twelve months of the bill is worth more than a 60 USD offer. Neither file holds any campaign history, so all three campaign numbers are assumptions.

## The data

`data/telco_customers.csv` is IBM's Telco Customer Churn sample, with 7,043 customers and 21 columns covering the contract, the services, the bill, the household and whether the customer had left. Of the 7,043, 1,869 churned, a rate of 26.54% (95% interval 25.51% to 27.57%). Because the file is one snapshot with no dates, no model here can be validated over time. Every notebook that fits a model on IBM's list holds out a fifth of the customers, stratified on churn with seed 42, which leaves 5,634 to train on and 1,409 held out, including 374 churners.

`data/iranian_churn.csv` is UCI dataset 563, real customers of an Iranian mobile operator, with usage from the first nine months of a year and churn at month twelve. Its 3,150 rows hold 300 exact copies, and dropping the copies leaves 2,850 customers with a churn rate of 15.65%. The same kind of split leaves 570 test customers, including 89 churners. Its columns share nothing with IBM's and it has no bills, so the second model stands on its own and the profit rule cannot be priced on it. [DATA_SOURCES.md](DATA_SOURCES.md) gives the sources, the licences, the meaning of each column, the audit of each file and the datasets that were looked at and left out.

## Results

Four models run on the same five cross validation folds of the 5,634 training customers. Each is wrapped in isotonic calibration with five folds, refitted on all 5,634 and scored once on the 1,409 held out customers, and the rule, which needs no fitting, is scored on the same customers. The selection rule, fixed before the test set was scored, keeps the simplest model unless another leads the simplest model's mean CV AUROC by more than one standard error. The intervals come from 1,000 bootstrap resamples of the held out customers, and the figures from the Model Training notebook run with seed 42.

| Approach | CV AUROC (mean ± sd) | Held out AUROC (95% bootstrap interval) |
|---|---|---|
| Rule, month to month first and the newest first | n/a | 0.7983 (0.7735 to 0.8223) |
| Logistic regression (shipped) | 0.8474 ± 0.0110 | 0.8455 (0.8229 to 0.8663) |
| Histogram gradient boosting | 0.8405 ± 0.0072 | 0.8414 (0.8183 to 0.8632) |
| CatBoost with default settings | 0.8445 ± 0.0099 | 0.8428 (0.8202 to 0.8636) |
| CatBoost tuned by 40 Optuna trials | 0.8505 ± 0.0116 | 0.8480 (0.8264 to 0.8691) |

Every model beats the rule, and none can be told apart from another. The four models land within 0.007 of each other on the held out customers, the intervals overlap almost completely, and only the rule's interval sits apart. Logistic regression ships because one standard error of its mean is 0.0049 and tuned CatBoost leads by 0.0031. Across four cuts of the folds the default CatBoost stays behind logistic regression every time, by 0.0029 to 0.0057, and the Optuna search was not rerun for the other cuts. The shipped model has an average precision of 0.6489 against a churn rate of 0.2654, a lift of 2.826 in the riskiest tenth and a Brier score of 0.136, against 0.195 for giving every customer the churn rate. Calling its riskiest 30% reaches 65.8% of churners, against 59.9% for the rule. Its mean prediction is within 2.1 points of the observed rate for every gender, age, contract and internet group checked, and isotonic calibration barely changes it (Brier 0.1363 before and 0.1360 after).

The Profit Against the Contact Threshold notebook prices the campaign on the same 1,409 held out customers with a 60 USD offer, a 25% save rate and a save worth twelve months of the bill.

| Policy | Customers called | Churners reached | Profit in USD (95% bootstrap interval) |
|---|---|---|---|
| Call when the expected value of the offer is above zero | 506 | 262 | 34,174 (27,671 to 40,060) |
| Call the riskiest 10% | 140 | 105 | 16,780 |
| Call everyone | 1,409 | 374 | -2,895 |

The rule stops at the peak of the profit curve, and the top is flat, within 5% of the best anywhere from 343 to 673 calls. On the same 1,000 resamples the rule leads the riskiest 10% by 12,174 to 22,160 USD. Most of that lead comes from how many customers are called. Weighting risk by the bill adds little. Ranking by risk alone and stopping at the same 506 calls makes 33,566 USD, and its own peak, 33,767 USD at 519 calls, is 407 USD below the rule's. Who gets called depends only on the break even, the offer cost over the save rate times twelve, so across save rates of 10% to 40% and offers of 30 to 120 USD the campaign runs from 1 call to 825. In eight of those nine cases the rule beats the riskiest 10% in at least 99% of 200 resamples. At a 10% save rate and a 60 USD offer it wins only 73% of resamples, with a gain from 669 USD below to 1,393 USD above, so the two are level there. The mistake that loses money is planning with too high a save rate. A list drawn for a 25% save rate loses 4,547 USD if the true rate is 10%, where a list drawn for 10% makes 2,083 USD.

The Leakage from SMOTE Before Cross Validation notebook supplies the SMOTE numbers. The 2025 notebooks scaled every row, oversampled the training rows with SMOTE and only then cut the folds, and reported a validation AUROC of 0.9368 for XGBoost against 0.8269 on test. The notebook repeats both orders with the same gradient boosted trees.

| Seed | Procedure | Validation AUROC | Test AUROC | Optimism |
|---|---|---|---|---|
| 42 | SMOTE, then cross validation | 0.938 | 0.832 | 0.106 |
| 42 | Cross validation, SMOTE inside each fold | 0.830 | 0.833 | -0.003 |
| 7 | SMOTE, then cross validation | 0.935 | 0.852 | 0.083 |
| 7 | Cross validation, SMOTE inside each fold | 0.826 | 0.848 | -0.022 |
| 2025 | SMOTE, then cross validation | 0.936 | 0.825 | 0.112 |
| 2025 | Cross validation, SMOTE inside each fold | 0.832 | 0.827 | 0.005 |

Seed 42 uses five folds and the other two seeds three. Every fold of the leaky procedure with seed 42 scores between 0.932 and 0.944, so the inflation belongs to the procedure itself and shows in every fold. The median validation churner sits 0.41 from the nearest training churner when SMOTE runs first and 1.77 when it runs inside the folds, so the leaky procedure mostly scores the model on near copies of points it trained on. With the order right, SMOTE still pushes the probabilities up, to a mean of 0.287 against 0.258 without it and 0.265 observed, and its Brier score is worse, 0.1445 against 0.1411. The pipeline here drops SMOTE.

The second model is scored in the Second Model on Real Iranian Operator Data notebook, on the 570 test customers. Its rule calls complainers first and, among those, the most failed calls first.

| Approach | CV AUROC (mean ± sd) | Held out AUROC (95% bootstrap interval) |
|---|---|---|
| Rule, complainers first and the most failed calls first | n/a | 0.701 (0.627 to 0.767) |
| Logistic regression | 0.932 ± 0.008 | 0.928 (0.900 to 0.950) |
| Histogram gradient boosting (shipped) | 0.985 ± 0.005 | 0.987 (0.977 to 0.994) |

Here gradient boosting leads by far more than one standard error, so the same selection rule that kept logistic regression on IBM's list ships gradient boosting. Its Brier score is 0.0287 against 0.1318 for the churn rate alone, and its mean prediction is 0.159 against a churn rate of 0.156. With the 48 calls the complaint list makes, the model reaches 48 churners and the list 42, of 89. Over 1,000 resamples the model's edge at that budget has a median of 6 churners and a 95% interval of 2 to 11, and it never reaches fewer. At 89 calls the model reaches 79 and the list 44, since only 190 of the 446 churners in the file ever complained. Left in, the 300 copied rows would have given 95 of 630 test rows an exact twin in training.

## The notebooks

Read the notebooks in this order. Each one reads its file from `data/` and rebuilds every feature and model it needs with seed 42, so any notebook also runs on its own. The run times come from the committed run and move with the load on the machine.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Telecom_Customer_Churn_Prediction_Exploratory_Data_Analysis_%28EDA%29.ipynb) | Who leaves IBM's fictional telco, how sure are the rates, which effects are other effects in disguise, and how far does a rule on contract and tenure get? | about 10 seconds |
| [Feature Engineering](notebooks/Telecom_Customer_Churn_Prediction_Feature_Engineering.ipynb) | Do the seven engineered features carry signal alone, do the features repeat the raw columns, and does the model need the features at all? | about one minute |
| [Model Training](notebooks/Telecom_Customer_Churn_Prediction_Model_Training.ipynb) | Does anything beat logistic regression by more than one standard error, can its probabilities be read as probabilities for every group, and which churners does it miss? | about eight minutes, most of it the 40 trial Optuna search |
| [Scoring the Example Customers](notebooks/Telecom_Customer_Churn_Prediction_Scoring_the_Example_Customers.ipynb) | Which of four example customers gets an offer, how far is each from the other decision, what drives each score, and does a batch of 24 new sign ups drift? | about 10 seconds |
| [Leakage from SMOTE Before Cross Validation](notebooks/Telecom_Customer_Churn_Prediction_Leakage_from_SMOTE_Before_Cross_Validation.ipynb) | How much did oversampling before the folds inflate validation, why, and what does SMOTE do to the probabilities and the campaign even in the right order? | about three and a half minutes |
| [Profit Against the Contact Threshold](notebooks/Telecom_Customer_Churn_Prediction_Profit_Against_the_Contact_Threshold.ipynb) | Where does the profit curve peak, what does weighting risk by the bill add, and how much rests on the save rate and the offer cost? | about 10 seconds |
| [Second Model on Real Iranian Operator Data](notebooks/Telecom_Customer_Churn_Prediction_Second_Model_on_Real_Iranian_Operator_Data.ipynb) | On real customers, does a model reach the churners a complaint list misses, whom does it get wrong, and does it serve every age group alike? | about three minutes |

## Quickstart

```bash
make setup       # uv sync --locked into .venv
make notebooks   # rerun all notebooks in place and keep the outputs
make check       # ruff, then execute every notebook without saving
```

Both datasets are committed, so nothing needs the network after `make setup`. `uv run jupyter lab` opens the notebooks when jupyterlab is installed in `.venv`. The project does not list jupyterlab as a dependency, so on a fresh setup `uv run --with jupyterlab jupyter lab` adds it for that session only. `make help` lists every target.

## Project structure

```text
Telecom-Customer-Churn-Prediction/
├── data/
│   ├── iranian_churn.csv       real Iranian operator customers, 3,150 rows
│   └── telco_customers.csv     IBM's fictional customer list, 7,043 rows
├── notebooks/
│   ├── Telecom_Customer_Churn_Prediction_Exploratory_Data_Analysis_(EDA).ipynb
│   ├── Telecom_Customer_Churn_Prediction_Feature_Engineering.ipynb
│   ├── Telecom_Customer_Churn_Prediction_Model_Training.ipynb
│   ├── Telecom_Customer_Churn_Prediction_Scoring_the_Example_Customers.ipynb
│   ├── Telecom_Customer_Churn_Prediction_Leakage_from_SMOTE_Before_Cross_Validation.ipynb
│   ├── Telecom_Customer_Churn_Prediction_Profit_Against_the_Contact_Threshold.ipynb
│   └── Telecom_Customer_Churn_Prediction_Second_Model_on_Real_Iranian_Operator_Data.ipynb
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── DATA_SOURCES.md
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

## Tech stack

| Part | Choice |
|---|---|
| Language | Python 3.12 and 3.13 |
| Environment | uv with `uv.lock`, `package = false` |
| Data | pandas, NumPy |
| Models and metrics | scikit-learn (logistic regression, histogram gradient boosting, isotonic calibration, permutation importance), CatBoost tuned with Optuna |
| Resampling | imbalanced-learn (SMOTE, in the leakage notebook only) |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel |
| Lint and format | ruff, pre-commit |

## Limitations and next steps

Every result on IBM's list describes a fictional company in a single snapshot, measured on one split of 1,409 held out customers with 374 churners. With no dates, nothing here shows how a model would hold up over time, and tenure may be capped at 72 months. The models are tied, and the selection rule picks the simplest of a tie. That choice is about cost and explanation, and says nothing about whether logistic regression is the better model in general.

The data caps what any model can reach. The 127 churners outside the riskiest 30% have a median tenure of 24 months and look like the customers who stayed in every column the file has, so no model on these 19 columns could rank those churners high without also ranking the stayers who look the same. Ranking is weaker inside groups, with an AUROC of 0.742 to 0.751 inside each contract type and 0.783 for senior citizens against 0.847 for everyone else. `gender` and `SeniorCitizen` are model inputs only because IBM's schema includes both columns, and the group checks show the probabilities are right on average for each group, which falls short of a fairness audit of who receives offers.

The save rate, the offer cost and the twelve month horizon are assumptions, and the save rate is the same for every customer. The model predicts who will leave and says nothing about whom an offer would change. Only a randomized campaign that makes the offer to some selected customers and holds it back from others can measure the save rate, and the same campaign would allow uplift modeling.

The explanations in the scoring notebook swap one group of columns at a time, which can build customers that do not occur, so the share credited to the bill is approximate. The drift check uses fixed thresholds of 0.1 and 0.25 whatever the batch size, and it alerted on all 100 random batches of 24 unchanged customers and on none of 100 batches of 240, so its overall status means something only for batches of a few hundred or more.

The SMOTE results rest on three seeds, one gradient boosted model with fixed settings and no calibration step. The Iranian model covers one operator and one twelve month window, with no prices and no dates, and its youngest and oldest age groups have no churners in the test set, so the error rates of those groups cannot be measured. Low usage is more likely a first sign of a customer already leaving than a cause of leaving, and nothing here tests that.

A randomized campaign would replace the assumed save rate with a measured one. Rerunning the Optuna search under other cuts of the folds would show how settled the tie between logistic regression and tuned CatBoost is, and a paired comparison on the same resamples would tighten the gaps between the models. A version of the bill gap that drops the sign and divides by the bill is worth testing, since the size of a bill change carries some signal (AUROC 0.628 past the first month) and the signed version carries none. Drift thresholds that depend on the batch size would make the status of a small batch mean something. For the Iranian model, a second year of the same operator's data, scored without retraining, would show whether the 0.987 survives time.
