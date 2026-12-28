
# Practical: Data Preprocessing and Visualization

!pip install matplotlib
# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("Titanic-Dataset.csv")


print("First 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())


print("\nDataset Shape:")
print(df.shape)


print("\nMissing Values:")
print(df.isnull().sum())




df['Age'] = df['Age'].fillna(df['Age'].median())


df['Embarked'] = df['Embarked'].fillna(
    df['Embarked'].mode()[0]
)


df.drop('Cabin', axis=1, inplace=True)


print("\nMissing Values After Preprocessing:")
print(df.isnull().sum())


print("\nDuplicate Records:")
print(df.duplicated().sum())


print("\nCleaned Dataset:")
print(df.head())


# ==========================================
# VISUALIZATION 1: Survival Count
# ==========================================

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x='Survived', hue='Survived',
              palette='Set2', legend=False)

plt.title('Survival Count of Titanic Passengers')
plt.xlabel('Survival (0 = Died, 1 = Survived)')
plt.ylabel('Number of Passengers')

plt.show()


# ==========================================
# VISUALIZATION 2: Gender vs Survival
# ==========================================

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x='Sex', hue='Survived',
              palette='Set2')

plt.title('Gender vs Survival')
plt.xlabel('Gender')
plt.ylabel('Number of Passengers')

plt.legend(title='Survived',
           labels=['Died', 'Survived'])

plt.show()


# ==========================================
# VISUALIZATION 3: Passenger Class vs Survival
# ==========================================

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x='Pclass', hue='Survived',
              palette='Set2')

plt.title('Passenger Class vs Survival')
plt.xlabel('Passenger Class')
plt.ylabel('Number of Passengers')

plt.legend(title='Survived',
           labels=['Died', 'Survived'])

plt.show()


# ==========================================
# VISUALIZATION 4: Age Distribution
# ==========================================

plt.figure(figsize=(8, 4))

sns.histplot(data=df, x='Age', bins=20,
             color='skyblue', edgecolor='black')

plt.title('Age Distribution of Titanic Passengers')
plt.xlabel('Age')
plt.ylabel('Number of Passengers')

plt.show()


# ==========================================
# FINAL CONCLUSION
# ==========================================
agg_stats = df.groupby(['Sex', 'Pclass'])['Survived'].agg(['mean', 'count'])
agg_stats['Survival Rate (%)'] = agg_stats['mean'] * 100


print("\nAggregate Survival Statistics by Gender and Class:")
print(agg_stats)



print("\nFinal Conclusion:")

print("1. Female passengers had higher survival rates than male passengers.")
print("2. First Class passengers had better survival rates compared to Second and Third Class passengers.")
print("3. Female First Class passengers had the highest survival rate (96.81%).")
print("4. Male Third Class passengers had the lowest survival rate (13.54%).")
print("5. Most passengers belonged to the young adult age groups.")
