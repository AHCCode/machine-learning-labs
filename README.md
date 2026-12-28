# Machine learning labs

Two labs from my master's in Artificial Intelligence at Mustapha Stambouli University of Mascara, Algeria (first semester, 2026/2027). Each notebook opens on GitHub with its saved results.

| Lab | Question | Short answer |
|---|---|---|
| [1. Regularisation on housing prices](01-regularisation-housing.ipynb) | Is the model with the best training fit the best model? | No. It was the worst of six on new data. |
| [2. Nearest neighbours or a decision tree?](02-classification-iris.ipynb) | Which model would you give to someone without a computer? | A tree that asks two questions. |

## 1. Regularisation on housing prices

I trained six models on 300 districts of the California housing data and tested them on 5,000 other districts.

| Model | Terms kept | Training error | Test error |
|---|---|---|---|
| Linear, 8 features | 8 | 0.611 | 0.692 |
| Polynomial, degree 2 | 44 | 0.494 | 0.814 |
| Polynomial, degree 3 | 164 | **0.345** | **13.420** |
| Degree 3 with ridge | 164 | 0.559 | 0.679 |
| Degree 3 with lasso | 21 | 0.536 | 0.684 |
| Degree 3 with elastic net | 22 | 0.538 | 0.683 |

Error is the RMSE in units of $100,000.

- The degree 3 model had the lowest training error and by far the highest test error. For one district worth $95,800 it predicted $62 million.
- A ridge penalty, chosen by cross-validation on the training data only, brought it back to the level of the plain linear model.
- For a short explanation I would choose the linear model: 8 terms, and a test error within 2% of the best.

![Predicted against true values for four models. The degree 3 model scatters widely, the regularised ones follow the diagonal.](images/housing-true-vs-predicted.png)

## 2. Nearest neighbours or a decision tree?

I compared a tuned nearest-neighbours model with a decision tree limited to two questions, on the Iris data (105 flowers for training, 45 for testing).

| Model | Correct on 45 test flowers | How it decides |
|---|---|---|
| Nearest neighbours, k = 26 | 43 | Compares the flower with 26 stored ones |
| Decision tree, depth 2 | 40 | Petal length, then petal width |

Repeated cross-validation also favours nearest neighbours (95.9% against 93.7% for tuned trees). For a printed field guide I would still choose the tree, because anyone can follow it without a computer.

![Regions of the decision tree at four depths, on petal length and petal width.](images/iris-tree-regions.png)

## How I worked

- The test data is used only for reporting, never for choosing a model.
- I wrote down a prediction before fitting, and kept it unchanged even when it was wrong.
- The random seed is fixed, so the results can be repeated.

## Run it

Python 3.12 or later.

```
pip install -r requirements.txt
jupyter lab
```

The first run of lab 1 downloads the California housing data through scikit-learn.

## Credits

The exercises, the evaluation rules and some starter code (the data split and small helper functions) come from the course handouts by M. Salem. The analysis, the answers, the figures and the conclusions are mine.

Ahmed Chaoui · [LinkedIn](https://www.linkedin.com/in/chaoui-ahmed)
