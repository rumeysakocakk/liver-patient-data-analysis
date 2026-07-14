import pandas as pd
import matplotlib.pyplot as plt

columns = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphotase", "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase", "Total_Proteins",
    "Albumin", "Albumin_and_Globulin_Ratio", "Dataset"
]

# Question 1 - Load dataset using Pandas
df = pd.read_csv(
    "Indian Liver Patient Dataset (ILPD)_1_new.csv",
    header=None,
    names=columns,
    na_values=["", " ", "NA", "N/A", "?"]
)

print("\nQUESTION 1 - Dataset")
print(df)


# Question 2 - Display first 8, 12 and 25 rows separately
print("\nQUESTION 2 - First 8 rows")
print(df.head(8))

print("\nQUESTION 2 - First 12 rows")
print(df.head(12))

print("\nQUESTION 2 - First 25 rows")
print(df.head(25))


# Question 3 - Check data type of at least 5 rows separately
print("\nQUESTION 3 - Data types of 5 rows")

for i in [2, 5, 8, 10, 15]:
    print("\nRow", i)
    print(df.iloc[i].apply(type))


# Question 4 - Check data type of whole columns
print("\nQUESTION 4 - Data types of columns")
print(df.dtypes)


# Question 5 - List column names of the dataframe
print("\nQUESTION 5 - Column names")
for col in df.columns:
    print(col)


# Question 6 - Copy dataframe and change integer columns to float and float columns to integer
df_changed = df.copy()

int_cols = df_changed.select_dtypes(include=["int64"]).columns
float_cols = df_changed.select_dtypes(include=["float64"]).columns

print("\nQUESTION 6 - Before changing")
print(df_changed.dtypes)

for col in int_cols:
    df_changed[col] = df_changed[col].astype(float)

for col in float_cols:
    df_changed[col] = df_changed[col].fillna(df_changed[col].mean()).astype(int)

print("\nQUESTION 6 - After changing")
print(df_changed.dtypes)


# Question 7 - Create a dataframe that contains non numeric columns
non_numeric_df = df.select_dtypes(exclude=["number"])

print("\nQUESTION 7 - Non numeric dataframe")
print(non_numeric_df)


# Question 8 - Display values using >, >=, <, <= and == operators
print("\nQUESTION 8 - Alkaline_Phosphotase > 300")
print(df[df["Alkaline_Phosphotase"] > 300])

print("\nQUESTION 8 - Total_Proteins >= 7")
print(df[df["Total_Proteins"] >= 7])

print("\nQUESTION 8 - Albumin_and_Globulin_Ratio < 1")
print(df[df["Albumin_and_Globulin_Ratio"] < 1])

print("\nQUESTION 8 - Direct_Bilirubin <= 0.5")
print(df[df["Direct_Bilirubin"] <= 0.5])

print("\nQUESTION 8 - Dataset == 2")
print(df[df["Dataset"] == 2])


# Question 9 - Perform grouping operations with aggregation functions
print("\nQUESTION 9.1 - Average Age by Dataset")
print(df.groupby("Dataset")["Age"].mean())

print("\nQUESTION 9.2 - Maximum Alkaline Phosphotase by Gender")
print(df.groupby("Gender")["Alkaline_Phosphotase"].max())

print("\nQUESTION 9.3 - Minimum Total Proteins by Dataset")
print(df.groupby("Dataset")["Total_Proteins"].min())

print("\nQUESTION 9.4 - Average Albumin and Globulin Ratio by Gender")
print(df.groupby("Gender")["Albumin_and_Globulin_Ratio"].mean())

print("\nQUESTION 9.5 - Average Aspartate Aminotransferase by Dataset")
print(df.groupby("Dataset")["Aspartate_Aminotransferase"].mean())


# Question 10 - Display rows 1-5 and first, second, fourth and sixth columns
print("\nQUESTION 10 - Rows 1-5 and selected columns")
print(df.iloc[0:5, [0, 1, 3, 5]])


# Question 11 - Display third through tenth rows and first four columns
print("\nQUESTION 11 - Rows 3-10 and first four columns")
print(df.iloc[2:10, 0:4])


# Question 12 - Perform filtering using custom criteria
print("\nQUESTION 12.1 - Patients younger than 40 and high enzyme value")
print(df[(df["Age"] < 40) & (df["Alamine_Aminotransferase"] > 50)])

print("\nQUESTION 12.2 - Patients with high total proteins")
print(df[df["Total_Proteins"] > 7])

print("\nQUESTION 12.3 - Female patients with low direct bilirubin")
print(df[(df["Gender"] == "Female") & (df["Direct_Bilirubin"] < 1)])


# Question 13 - Perform slicing using index and column names
print("\nQUESTION 13 - Slicing with index and column names")
print(
    df.loc[
        10:20,
        ["Age", "Gender", "Alkaline_Phosphotase", "Total_Proteins"]
    ]
)


# Question 14 - Perform slicing using only index values
print("\nQUESTION 14 - Slicing with index only")
print(df.iloc[10:20, 4:9])


# Question 15 - Check null values for each column
print("\nQUESTION 15 - Null values for each column")
print(df.isnull().sum())


# Question 16 - Display total number of null values
print("\nQUESTION 16 - Total null values")
print(df.isnull().sum().sum())


# Question 17 - Fill missing values using mean, minimum and maximum values
print("\nQUESTION 17 - Filling null values")

null_columns = df.columns[df.isnull().any()]
print("\nColumns with null values:")
print(null_columns.tolist())

numeric_columns = df.select_dtypes(include=["int64", "float64"]).columns
non_numeric_columns = df.select_dtypes(exclude=["int64", "float64"]).columns

df_mean = df.copy()
df_min = df.copy()
df_max = df.copy()

for col in numeric_columns:
    df_mean[col] = df_mean[col].fillna(df_mean[col].mean())
    df_min[col] = df_min[col].fillna(df_min[col].min())
    df_max[col] = df_max[col].fillna(df_max[col].max())

for col in non_numeric_columns:
    df_mean[col] = df_mean[col].fillna(df_mean[col].mode()[0])
    df_min[col] = df_min[col].fillna(df_min[col].mode()[0])
    df_max[col] = df_max[col].fillna(df_max[col].mode()[0])

print("\nMean filled dataframe")
print(df_mean.head())

print("\nMinimum filled dataframe")
print(df_min.head())

print("\nMaximum filled dataframe")
print(df_max.head())


# Question 18 - Export filled dataframe to a new CSV file
df_filled = df_mean.copy()
df_filled.to_csv("ILPD_rumeysa.csv", index=False)

print("\nQUESTION 18 - CSV file exported")


# Question 19 - Create visualizations using Matplotlib
visual_df = pd.read_csv("ILPD_rumeysa.csv")

plt.figure(figsize=(7, 5))
plt.hist(visual_df["Total_Proteins"].dropna(), bins=12)
plt.title("Histogram of Total Proteins")
plt.xlabel("Total Proteins")
plt.ylabel("Frequency")

plt.figure(figsize=(7, 7))
visual_df["Dataset"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Pie Chart of Dataset")
plt.ylabel("")

plt.figure(figsize=(8, 5))
visual_df.groupby("Dataset")["Albumin"].mean().plot(kind="bar")
plt.title("Average Albumin by Dataset")
plt.xlabel("Dataset")
plt.ylabel("Average Albumin")

plt.figure(figsize=(8, 5))
plt.plot(visual_df["Alkaline_Phosphotase"].head(50))
plt.title("Line Graph of Alkaline Phosphotase")
plt.xlabel("Patient Index")
plt.ylabel("Alkaline Phosphotase")

plt.figure(figsize=(8, 5))
plt.scatter(visual_df["Age"], visual_df["Albumin"])
plt.title("Scatter Plot: Age vs Albumin")
plt.xlabel("Age")
plt.ylabel("Albumin")

plt.figure(figsize=(7, 5))
plt.boxplot(visual_df["Total_Bilirubin"].dropna())
plt.title("Box Plot of Total Bilirubin")
plt.ylabel("Total Bilirubin")

plt.show()

print("\nProgram finished")