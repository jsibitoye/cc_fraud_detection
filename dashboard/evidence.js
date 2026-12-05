// Generated from the tracked aggregate reports with npm run evidence:sync.
export const datasets = {
  "ulb": {
    "transactions": 42439,
    "fraud": 52,
    "periods": 6,
    "defaultBudget": "50",
    "budgets": {
      "10": {
        "label": "0.10% per hour",
        "reviews": 39,
        "matches": {
          "amount": 0,
          "catboost": 28,
          "logistic": 25
        }
      },
      "50": {
        "label": "0.50% per hour",
        "reviews": 209,
        "matches": {
          "amount": 1,
          "catboost": 42,
          "logistic": 40
        }
      },
      "100": {
        "label": "1.00% per hour",
        "reviews": 422,
        "matches": {
          "amount": 2,
          "catboost": 42,
          "logistic": 42
        }
      }
    }
  },
  "handbook": {
    "transactions": 412221,
    "fraud": 3673,
    "periods": 43,
    "defaultBudget": "50",
    "budgets": {
      "25": {
        "label": "25 per day",
        "reviews": 1075,
        "matches": {
          "forest-e": 876,
          "xgboost-e": 841,
          "catboost-e": 747,
          "amount_first": 818,
          "logistic-b": 778,
          "logistic-e": 593,
          "random": 9.58071404940221
        }
      },
      "50": {
        "label": "50 per day",
        "reviews": 2150,
        "matches": {
          "forest-e": 1025,
          "xgboost-e": 1005,
          "catboost-e": 979,
          "amount_first": 875,
          "logistic-b": 863,
          "logistic-e": 825,
          "random": 19.16142809880442
        }
      },
      "100": {
        "label": "100 per day",
        "reviews": 4300,
        "matches": {
          "forest-e": 1095,
          "xgboost-e": 1117,
          "catboost-e": 1092,
          "amount_first": 925,
          "logistic-b": 915,
          "logistic-e": 944,
          "random": 38.32285619760884
        }
      },
      "200": {
        "label": "200 per day",
        "reviews": 8600,
        "matches": {
          "forest-e": 1160,
          "xgboost-e": 1201,
          "catboost-e": 1191,
          "amount_first": 997,
          "logistic-b": 989,
          "logistic-e": 1069,
          "random": 76.64571239521769
        }
      },
      "0_5_percent": {
        "label": "0.50% per day",
        "reviews": 2044,
        "matches": {
          "forest-e": 1017,
          "xgboost-e": 1000,
          "catboost-e": 965,
          "amount_first": 869,
          "logistic-b": 861,
          "logistic-e": 814,
          "random": 18.21105469998223
        }
      }
    }
  }
};
