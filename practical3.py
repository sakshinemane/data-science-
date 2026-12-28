
# Practical: Data Manipulation Using Iris Dataset


import pandas as pd


columns = [
    'Id',
    'sepal length',
    'sepal width',
    'petal length',
    'petal width',
    'class'
]

df = pd.read_csv("iris.csv")
df.columns = columns


print("\nFIRST FIVE RECORDS:")
print(df.head())


print("\nDATASET INFORMATION:")
df.info()


print("\nSTATISTICAL SUMMARY:")
print(df.iloc[:, 1:5].describe())


print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nFLOWERS WITH PETAL LENGTH GREATER THAN 4:")
filtered_data = df[df['petal length'] > 4]
print(filtered_data)


print("\nONLY IRIS SETOSA FLOWERS:")
setosa = df[df['class'] == 'Iris-setosa']
print(setosa)


print("\nGROUP DATA BY SPECIES:")
grouped = df.groupby('class')
print(grouped.size())

print("\nSUM OF PETAL LENGTH:")
print(grouped['petal length'].sum())


print("\nMEAN OF PETAL LENGTH:")
print(grouped['petal length'].mean())


print("\nCOUNT OF PETAL LENGTH:")
print(grouped['petal length'].count())


print("\nMINIMUM PETAL LENGTH:")
print(grouped['petal length'].min())


print("\nMAXIMUM PETAL LENGTH:")
print(grouped['petal length'].max())


print("\nALL AGGREGATE STATISTICS:")
aggregate = grouped['petal length'].agg(
    ['sum', 'mean', 'count', 'min', 'max']
)
print(aggregate)


print("\nDATA MANIPULATION COMPLETED SUCCESSFULLY!")
