
# Practical: Linear Algebra Using NumPy

# Step 1: Import NumPy
import numpy as np

# Step 2: Create a 3x3 matrix
A = np.array([
    [1, 2, 3],
    [0, 1, 4],
    [5, 6, 0]
])

print("Original Matrix:")
print(A)

# Step 3: Calculate Determinant
det = np.linalg.det(A)

print("\nDeterminant:")
print(round(det))

# Step 4: Calculate Inverse
inverse = np.linalg.inv(A)

print("\nInverse of Matrix:")
print(inverse)

# Step 5: Solve Linear Equations
# 2x + 3y = 10
# 4x + 5y = 20

B = np.array([
    [2, 3],
    [4, 5]
])

C = np.array([10, 20])

solution = np.linalg.solve(B, C)

print("\nSolution of Linear Equations:")
print("x =", solution[0])
print("y =", solution[1])
