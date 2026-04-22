import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ------------------ LOAD ORIGINAL DATA ------------------
df_full = pd.read_csv(r"C:\Users\LENOVO\Downloads\Electric_Vehicle_Population_Data.csv")

print("Original Dataset Shape:", df_full.shape)

# ------------------ PRINT BASIC INFO ------------------
print("\nFirst 5 rows:")
print(df_full.head())

print("\nColumns:")
print(df_full.columns)

print("\nInfo:")
print(df_full.info())

print("\nSummary:")
print(df_full.describe())

# ------------------ MISSING VALUES ------------------
print("\nMissing Values Count:")
print(df_full.isnull().sum())

# ------------------ CREATE CLEAN DATA ------------------
df_clean = df_full.copy()

df_clean = df_clean[['Model Year', 'Make', 'Model', 'Electric Range', 'Legislative District']]

# Fill numeric values
df_clean = df_clean.fillna(df_clean.mean(numeric_only=True))

# Fill categorical values
df_clean['Make'] = df_clean['Make'].fillna(df_clean['Make'].mode()[0])
df_clean['Model'] = df_clean['Model'].fillna(df_clean['Model'].mode()[0])

# Remove duplicates
df_clean = df_clean.drop_duplicates()

# Remove zero values (important)
df_clean = df_clean[df_clean['Electric Range'] > 0]

print("\nCleaned Dataset Shape:", df_clean.shape)

# ------------------ HISTOGRAM ------------------
plt.figure()
plt.hist(df_clean['Electric Range'], bins=30)
plt.title("Electric Range Distribution")
plt.xlabel("Range")
plt.ylabel("Frequency")
plt.show()

# ------------------ BAR CHART ------------------
top_makes = df_full['Make'].value_counts().head(10)

plt.figure()
top_makes.plot(kind='bar')
plt.title("Top 10 EV Manufacturers")
plt.xlabel("Make")
plt.ylabel("Count")
plt.show()

# ------------------ PIE CHART (CORRECT) ------------------
top_brands = df_full['Make'].value_counts().head(5)

plt.figure()
top_brands.plot(kind='pie', autopct='%1.1f%%')
plt.title("EV Brand Share (Full Dataset)")
plt.ylabel("")
plt.show()

# ------------------ SCATTER ------------------
plt.figure()
sns.scatterplot(x='Model Year', y='Electric Range', data=df_clean)
plt.title("Model Year vs Electric Range")
plt.show()

# ------------------ LINE GRAPH ------------------
yearly_avg = df_clean.groupby('Model Year')['Electric Range'].mean()

plt.figure()
yearly_avg.plot()
plt.title("EV Range Trend Over Years")
plt.xlabel("Year")
plt.ylabel("Average Range")
plt.show()

# ------------------ BOXPLOT ------------------
plt.figure()
sns.boxplot(x=df_clean['Electric Range'])
plt.title("Outliers in Electric Range")
plt.show()

# ------------------ COUNT PLOT ------------------
plt.figure()
sns.countplot(x='Model Year', data=df_clean)
plt.xticks(rotation=90)
plt.title("Vehicle Count by Year")
plt.show()

# ------------------ PAIRPLOT ------------------
sns.pairplot(df_clean[['Model Year', 'Electric Range', 'Legislative District']])
plt.show()

# ------------------ CORRELATION MATRIX ------------------
corr = df_clean[['Model Year', 'Electric Range', 'Legislative District']].corr()

print("\nCorrelation Matrix:")
print(corr)

# ------------------ HEATMAP ------------------
plt.figure()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ------------------ LINEAR REGRESSION ------------------
X = df_clean[['Model Year']]
y = df_clean['Electric Range']

model = LinearRegression()
model.fit(X, y)

print("\nRegression Results:")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)


# ------------------ REGRESSION GRAPH ------------------
plt.figure()

# Scatter (actual data)
sns.scatterplot(x='Model Year', y='Electric Range', data=df_clean)

# Regression line
sns.regplot(x='Model Year', y='Electric Range', data=df_clean, scatter=False)

plt.title("Linear Regression: Model Year vs Electric Range")
plt.xlabel("Model Year")
plt.ylabel("Electric Range")
plt.show()

# Correct prediction
future = pd.DataFrame([[2030]], columns=['Model Year'])
pred = model.predict(future)

print("Predicted EV Range in 2030:", pred[0])

# ------------------ INSIGHTS ------------------
print("\n--- FINAL INSIGHTS ---")
print("1. EV adoption is increasing over time.")
print("2. Electric range improves in newer vehicles.")
print("3. Tesla dominates EV market share.")
print("4. Data shows strong technological growth trend.")
print("5. Regression predicts future improvement in EV range.")
