import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Style
sns.set_style("whitegrid") 

# LOAD DATA
df = pd.read_csv(r"C:/Users/hp/OneDrive/Desktop/Python Project/Python Advance Project.csv")

# BASIC INFO
print("\n===== DATASET INFO =====")
print("Rows:", df.shape[0]) 
print("Columns:", df.shape[1]) 
print("\nColumn Names:", df.columns.tolist()) 
print("\nMissing Values:\n", df.isnull().sum())

# DATA CLEANING    
df['last_update'] = pd.to_datetime(
      df['last_update'],
    format='%d-%m-%Y %H:%M:%S',
    errors='coerce'
)   

df = df.dropna(subset=[
    'state', 'city', 'pollutant_id',
    'pollutant_min', 'pollutant_max',
    'pollutant_avg', 'last_update'
]) 

# 1. BAR CHART - Avg Pollution by State
state_avg = df.groupby('state')['pollutant_avg'].mean().sort_values(ascending=False)
plt.figure(figsize=(10,6)) 
state_avg.plot(kind='bar', color='skyblue', edgecolor='black')
plt.title("Average Pollution by State", fontsize=14)
plt.xlabel("State")
plt.ylabel("Pollution Level")
plt.xticks(rotation=45)
plt.tight_layout() 
plt.show()

# 2. PIE CHART - Pollutant Types
pollutant_counts = df['pollutant_id'].value_counts()

plt.figure(figsize=(7,7))
plt.pie(
+++    pollutant_counts,
    labels=pollutant_counts.index, 
    autopct='%1.1f%%', 
    colors=plt.cm.Set3.colors
)
plt.title("Pollutant Type Distribution", fontsize=14)
plt.tight_layout()
plt.show()

# 3. BAR CHART - TOP 10 MOST POLLUTED CITIES
city_avg = df.groupby('city')['pollutant_avg'].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,6))
city_avg.plot(kind='bar', color='#C0392B', edgecolor='black')
plt.title("Top 10 Most Polluted Cities", fontsize=14)
plt.xlabel("City")
plt.ylabel("Pollution Level")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 4. SCATTER PLOT - Min vs Max Pollution  ( Relationship between two variables )
plt.figure(figsize=(8,6))
plt.scatter(df['pollutant_min'], df['pollutant_max'], color='purple', alpha=0.6)  
plt.title("Min vs Max Pollution", fontsize=14)
plt.xlabel("Minimum Pollution")
plt.ylabel("Maximum Pollution")
plt.tight_layout()
plt.show()

# 5. REGRESSION LINE   (Trend + prediction line)
plt.figure(figsize=(8,6))
sns.regplot(
    x='pollutant_min',
    y='pollutant_max',
    data=df,
    scatter_kws={'color': 'blue'},
    line_kws={'color': 'red'}
)
plt.title("Regression Analysis", fontsize=14)
plt.xlabel("Minimum Pollution")
plt.ylabel("Maximum Pollution")
plt.tight_layout()
plt.show()

# 6. HEATMAP (Correlation between variables)
plt.figure(figsize=(6,5))
sns.heatmap(
    df[['pollutant_min', 'pollutant_max', 'pollutant_avg']].corr(),  
    annot=True,           
    cmap='coolwarm'
)
plt.title("Correlation Heatmap", fontsize=14)
plt.tight_layout()
plt.show()


# 7. BOX PLOT - State Distribution (Spread + outliers)
plt.figure(figsize=(10,6))
sns.boxplot(
    x='state',
    y='pollutant_avg',
    data=df,
    hue='state',
    palette='Set2',
    legend=False
)
plt.title("Pollution Distribution by State", fontsize=14)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 8. OUTLIER DETECTION & CAPPING   (Improve data quality)
def cap_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df[column] = df[column].clip(lower, upper)
    return df

# Before capping
plt.figure(figsize=(8,5))
sns.boxplot(y=df['pollutant_avg'], color='red')
plt.title("Before Outlier Treatment", fontsize=14)
plt.tight_layout()
plt.show()

# Apply capping
df = cap_outliers(df, 'pollutant_avg')

# After capping
plt.figure(figsize=(8,5))
sns.boxplot(y=df['pollutant_avg'], color='green')
plt.title("After Outlier Treatment", fontsize=14)
plt.tight_layout()
plt.show()

# 9. MACHINE LEARNING MODEL
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

X = df[['pollutant_min', 'pollutant_max']]
y = df['pollutant_avg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n===== MODEL PERFORMANCE =====")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# 10. ACTUAL VS PREDICTED GRAPH
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.6)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted Pollution", fontsize=14)
plt.tight_layout()
plt.show()
