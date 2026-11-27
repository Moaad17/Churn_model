from monitoring import load_monitoring_data

reference_data, current_data = load_monitoring_data()

print("Reference data:", reference_data.shape)
print("Current data:", current_data.shape)

print("\nReference columns:")
print(reference_data.columns.tolist())

print("\nCurrent columns:")
print(current_data.columns.tolist())