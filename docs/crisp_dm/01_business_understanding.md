# Business Understanding

## Problem

Missed fraud leaves fraudulent activity undetected. False alerts consume investigation time and can inconvenience legitimate customers. Needle studies this tradeoff using BankSim transactions.

## Business Context

Banks screen large transaction volumes while investigators have limited capacity. A useful fraud-detection process must therefore identify suspicious transactions without creating an unmanageable number of false alerts.

## Why Machine Learning and Data Mining

Fraud is rare and may depend on combinations of transaction, customer and merchant attributes. Data mining can reveal these patterns, while supervised machine learning can rank transactions by fraud risk for comparison with simple baselines. Model results still require investigator review and evaluation against the stated success criteria.

## Objectives

Identify fraudulent transactions while controlling unnecessary false alerts. The analytical goal is transaction-level binary fraud prediction.

## Stakeholders

The main stakeholders are customers, fraud investigators, and bank risk and operations teams.

## Success criteria

Compare precision, recall, precision-recall performance, confusion counts and alert volume against baselines. Accuracy alone hides poor fraud detection when legitimate transactions dominate. Numerical targets require agreement on acceptable missed fraud and false alerts.

## Constraints

BankSim does not provide operational costs or investigation-capacity assumptions, so model thresholds cannot be tied to a real banking cost function.

## Project Plan

1. Define the fraud-detection problem, stakeholders, constraints and success criteria.
2. Acquire and preserve the source data with its provenance.
3. Describe and explore the data, then assess its quality.
4. Prepare the analytical table with reproducible transformations and validation.
5. Develop candidate models using an evaluation design suited to rare fraud labels.
6. Compare models with baselines using the agreed success measures.
7. Document the results, limitations, reproducibility steps and scope limits.

The current implementation covers collection, exploration, preparation, modeling and temporal evaluation. Deployment is outside scope. Detailed selection rules are in the [modeling protocol](../ml/protocol.md), with observed outcomes in [results](../ml/results.md).
