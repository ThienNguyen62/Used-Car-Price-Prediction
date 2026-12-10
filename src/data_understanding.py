import pandas as pd

# Đọc dữ liệu từ file CSV
df = pd.read_csv("data/raw/cars.csv")

# Hiển thị 5 dòng đầu tiên
print("=== SAMPLE DATA ===")
print(df.head())

# Kiểm tra kích thước dữ liệu
print("\n=== DATA SHAPE ===")
print(df.shape)

# Hiển thị tên các thuộc tính
print("\n=== COLUMNS ===")
print(df.columns.tolist())

# Kiểm tra kiểu dữ liệu của từng thuộc tính
print("\n=== DATA TYPES ===")
print(df.dtypes)