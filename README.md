# plp-ai-week-3print(students.shape)
students.info()
print(students.isnull().sum())
students.describe()
students["at_risk"].value_counts()
print("Average score:", students["final_score"].mean())
print("Highest score:", students["final_score"].max())
print("Lowest score:", students["final_score"].min())
students.groupby("at_risk")["final_score"].mean()
This Python code creates a Student Performance Prediction dataset using NumPy and Pandas. It generates 300 student records that can be used to train a machine learning model to predict student performance and identify students who may be at risk of failing.

### 1\. What the code does

| Column           | Meaning                         |
| ---------------- | ------------------------------- |
| hours_studied    | Hours spent studying            |
| attendance       | Student attendance percentage   |
| previous_score   | Previous exam score             |
| assignments_done | Number of assignments completed |
| final_score      | Final exam score                |
| at_risk          | 1 = At risk, 0 = Not at risk    |

### 2\. Explanation of important code

* `np.random.default_rng(2026)` – Generates reproducible random data.

* `n = 300` – Creates 300 students.

* `rng.uniform()` – Generates random decimal values within a range.

* `rng.integers()` – Generates random whole numbers.

* `pd.DataFrame()` – Organizes the data into a table.

* `.clip(0, 100)` – Keeps scores between 0 and 100.

* `.round(0)` – Rounds scores to whole numbers.

* `.astype(int)` – Converts True/False into 1/0.

* `students.head()` – Displays the first five students.

### 3\. Continue with these commands

Run these in separate notebook cells.

Cell 2: Inspect the dataset

```python
print(students.shape)
students.info()
print(students.isnull().sum())
```

Cell 3: Display statistics

```python
students.describe()
```

Cell 4: Check students at risk

```python
students["at_risk"].value_counts()
```

Cell 5: Calculate average performance

```python
print("Average score:", students["final_score"].mean())
print("Highest score:", students["final_score"].max())
print("Lowest score:", students["final_score"].min())
```

Cell 6: Compare at-risk and non-at-risk students

```python
students.groupby("at_risk")["final_score"].mean()
```

### 4\. Machine learning project goal

Project objective

Build a machine learning model that predicts whether a student is at risk of failing based on:

* Hours studied

* Attendance

* Previous examination scores

* Assignments completed

This is a supervised machine learning classification problem because the dataset already contains the `at_risk` target column.

Next step: Train a Logistic Regression model using Scikit-learn to predict students who may be at risk.
